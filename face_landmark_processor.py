#!/usr/bin/env python3
"""
Face Landmark Processor

Intelligent landmark processing for ArcFace alignment with:
- DARK sub-pixel extraction from heatmaps
- Master-Slave Kalman architecture (centroid + scale + 5 normalized deltas)
- Voting-based centroid/scale fusion with confidence weighting
- EMA-based quality gating to prevent decision flickering

Designed for preprocessing video streams with moving crops.
"""

import numpy as np
from enum import Enum
from typing import Optional, Tuple, Dict, NamedTuple, List


class LandmarkStatus(Enum):
    """Status of landmark processing result."""
    READY = "ready"                    # All 5 points meet quality threshold
    SKIPPED_LOW_QUALITY = "skipped"    # Quality too low, normal operation
    SKIPPED_TOTAL_LOSS = "total_loss"  # All points unreliable
    SKIPPED_POSE = "pose"              # Face turned away (yaw/pitch exceeded)
    ERROR = "error"                    # Processing error


class CropInfo(NamedTuple):
    """Information about crop position in original frame."""
    x: int          # Crop X offset in original frame
    y: int          # Crop Y offset in original frame
    width: int      # Crop width (before padding)
    height: int     # Crop height (before padding)
    timestamp: float  # Frame timestamp (GStreamer PTS in nanoseconds)
    time_of_day: str = 'day'  # 'day', 'night', or 'twilight' - for profile switching
    # Padding info (for square padding before HRNet)
    # When crop is not square, black bars are added to make it square
    pad_x: int = 0        # X offset of original crop within padded square
    pad_y: int = 0        # Y offset of original crop within padded square
    padded_size: int = 0  # Size of padded square (0 = no padding, use max(width, height))


class LandmarkResult(NamedTuple):
    """Result of landmark processing."""
    status: LandmarkStatus
    landmarks_5: Optional[np.ndarray]  # [5, 2] in crop coordinates, or None
    confidences_5: Optional[np.ndarray]  # [5] confidence for each point
    smooth_scores: np.ndarray          # [5] EMA smoothed quality scores
    min_smooth_score: float            # Minimum of smooth_scores
    yaw_deg: Optional[float] = None    # Head rotation left(-)/right(+)
    pitch_deg: Optional[float] = None  # Head rotation down(-)/up(+)


# =============================================================================
# Anatomical Template (from ArcFace 112x112 reference points)
# =============================================================================
# NOTE: Template values moved to FaceLandmarkProcessor.__init__ for debugging
# These were previously global numpy arrays - testing if that causes Yocto reset

# Template values (as plain Python, not numpy - created in __init__):
# TEMPLATE_CENTROID = [56.0262, 71.9008]
# TEMPLATE_SCALE = 20.8126
# TEMPLATE_DELTAS_NORM = [
#     [-0.8520, -0.9708],  # left_eye
#     [ 0.8411, -0.9801],  # right_eye
#     [-0.0000, -0.0079],  # nose
#     [-0.6956,  0.9833],  # mouth_left
#     [ 0.7065,  0.9755],  # mouth_right
# ]
# TEMPLATE_LEVERAGE = [1.29, 1.29, 0.01, 1.20, 1.20]

print("[LANDMARK-DBG] Module loaded (no global numpy arrays)")


# =============================================================================
# Master Kalman Filter (Centroid Tracking)
# =============================================================================

class MasterKalmanFilter:
    """
    Kalman filter for tracking face centroid in global coordinates.
    
    State: [x, y, vx, vy] - position and velocity
    Uses voting-based measurement from all 5 landmarks.
    """
    
    def __init__(self, process_noise_q: float = 0.1,
                 friction: float = 0.9):
        """
        Args:
            process_noise_q: Process noise (higher = more responsive)
            friction: Velocity damping per frame (0.9 = 10% decay)
        """
        self.q = process_noise_q
        self.friction = friction
        
        # State [x, y, vx, vy]
        self.x = np.zeros(4, dtype=np.float64)
        
        # Covariance matrix
        # Low P for position (trust first measurement), high P for velocity (unknown)
        self.P = np.diag([1.0, 1.0, 1e4, 1e4]).astype(np.float64)
        
        # Process noise
        self.Q = np.diag([self.q, self.q, self.q * 2, self.q * 2]).astype(np.float64)
        
        # Measurement matrix (observe position only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)
        
        self.initialized = False
        self.last_timestamp = None
    
    def reset(self):
        """Reset filter state."""
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.diag([1.0, 1.0, 1e4, 1e4]).astype(np.float64)
        self.initialized = False
        self.last_timestamp = None
    
    def _make_F(self, dt: float) -> np.ndarray:
        """Create state transition matrix with friction."""
        return np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, self.friction, 0],
            [0, 0, 0, self.friction]
        ], dtype=np.float64)
    
    def predict(self, timestamp: float) -> np.ndarray:
        """
        Predict next state.
        
        Args:
            timestamp: Current frame timestamp
            q_factor: Multiplier for process noise Q (default 1.0, higher = more responsive)
            
        Returns:
            Predicted position [x, y]
        """
        if not self.initialized:
            return self.x[:2].copy()
        
        # Calculate dt
        if self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp
            # Clamp dt to reasonable range
            dt = np.clip(dt, 0.001, 0.2)  # 5 FPS to 1000 FPS
        else:
            dt = 0.04  # Default 25 FPS
        
        F = self._make_F(dt)
        
        # State prediction
        self.x = F @ self.x
        
        # Covariance prediction with adaptive Q
        self.P = F @ self.P @ F.T + self.Q * dt
        
        return self.x[:2].copy()
    
    def predict_only(self, timestamp: float) -> np.ndarray:
        """
        Get prediction WITHOUT modifying state (for innovation calculation).
        
        Args:
            timestamp: Current frame timestamp
            
        Returns:
            Predicted position [x, y] (state unchanged)
        """
        if not self.initialized:
            return self.x[:2].copy()
        
        # Calculate dt
        if self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp
            dt = np.clip(dt, 0.001, 0.2)
        else:
            dt = 0.04
        
        F = self._make_F(dt)
        
        # Return predicted position without modifying state
        predicted_x = F @ self.x
        return predicted_x[:2].copy()
    
    def update(self, measurement: np.ndarray, R: np.ndarray, 
               timestamp: float, q_factor: float = 1.0) -> np.ndarray:
        """
        Update state with measurement.
        
        Args:
            measurement: Observed centroid [x, y]
            R: Measurement noise covariance [2, 2]
            timestamp: Current frame timestamp
            q_factor: Multiplier for process noise Q (higher during maneuvers)
            
        Returns:
            Filtered position [x, y]
        """
        if not self.initialized:
            # First measurement - initialize
            self.x[:2] = measurement
            self.x[2:] = 0  # Zero velocity
            self.initialized = True
            self.last_timestamp = timestamp
            return self.x[:2].copy()
        
        # Calculate dt
        if self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp
            dt = np.clip(dt, 0.001, 0.2)
        else:
            dt = 0.04
        
        F = self._make_F(dt)
        
        # State prediction
        self.x = F @ self.x
        
        # Covariance prediction with adaptive Q (q_factor for maneuvers)
        self.P = F @ self.P @ F.T + self.Q * dt * q_factor
        
        # Innovation
        y = measurement - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # State update
        self.x = self.x + K @ y
        
        # Covariance update
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        
        self.last_timestamp = timestamp
        
        return self.x[:2].copy()
    
    def get_position(self) -> np.ndarray:
        """Get current position estimate."""
        return self.x[:2].copy()
    
    def get_velocity(self) -> np.ndarray:
        """Get current velocity estimate."""
        return self.x[2:].copy()
    


# =============================================================================
# Scale Kalman Filter (1D)
# =============================================================================

class ScaleKalmanFilter:
    """
    Kalman filter for tracking face scale (zoom level).
    
    State: [scale, v_scale] - scale and rate of change
    """
    
    def __init__(self, process_noise_q: float = 0.01,
                 friction: float = 0.9):
        """
        Args:
            process_noise_q: Process noise for scale
            friction: Scale velocity damping
        """
        self.q = process_noise_q
        self.friction = friction
        
        # State [scale, v_scale]
        self.x = np.array([1.0, 0.0], dtype=np.float64)
        
        # Covariance - low for scale (trust first measurement), high for velocity
        self.P = np.diag([1.0, 1e4]).astype(np.float64)
        
        # Process noise
        self.Q = np.diag([self.q, self.q * 2]).astype(np.float64)
        
        self.initialized = False
        self.last_timestamp = None
    
    def reset(self):
        """Reset filter state."""
        self.x = np.array([1.0, 0.0], dtype=np.float64)
        self.P = np.diag([1.0, 1e4]).astype(np.float64)
        self.initialized = False
        self.last_timestamp = None
    
    def predict(self, timestamp: float) -> float:
        """Predict next scale."""
        if not self.initialized:
            return self.x[0]
        
        if self.last_timestamp is not None:
            dt = np.clip(timestamp - self.last_timestamp, 0.001, 0.2)
        else:
            dt = 0.04
        
        # State transition
        F = np.array([
            [1, dt],
            [0, self.friction]
        ], dtype=np.float64)
        
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt
        
        # Scale must be positive
        self.x[0] = max(self.x[0], 0.1)
        
        return self.x[0]
    
    def update(self, measurement: float, R: float, 
               timestamp: float, q_factor: float = 1.0) -> float:
        """
        Update with scale measurement.
        
        Args:
            measurement: Observed scale
            R: Measurement noise variance
            timestamp: Current frame timestamp
            q_factor: Multiplier for process noise Q
            
        Returns:
            Filtered scale
        """
        if not self.initialized:
            self.x[0] = measurement
            self.x[1] = 0
            self.initialized = True
            self.last_timestamp = timestamp
            return self.x[0]
        
        # Calculate dt
        if self.last_timestamp is not None:
            dt = np.clip(timestamp - self.last_timestamp, 0.001, 0.2)
        else:
            dt = 0.04
        
        # State transition
        F = np.array([
            [1, dt],
            [0, self.friction]
        ], dtype=np.float64)
        
        # Predict with adaptive Q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt * q_factor
        
        # Scale must be positive
        self.x[0] = max(self.x[0], 0.1)
        
        # 1D Kalman update
        H = np.array([[1, 0]], dtype=np.float64)
        
        y = measurement - self.x[0]
        S = self.P[0, 0] + R
        K = self.P[:, 0:1] / S
        
        self.x = self.x + (K @ np.array([[y]])).flatten()
        self.P = self.P - K @ H @ self.P
        
        # Ensure positive scale
        self.x[0] = max(self.x[0], 0.1)
        
        self.last_timestamp = timestamp
        
        return self.x[0]
    
    def get_scale(self) -> float:
        """Get current scale estimate."""
        return self.x[0]


# =============================================================================
# Slave Kalman Filter (Normalized Delta Tracking)
# =============================================================================

class SlaveKalmanFilter:
    """
    Kalman filter for tracking normalized delta (shape vector).
    
    State: [dx, dy, vdx, vdy] - normalized offset from centroid and velocity
    Operates in scale-invariant space (deltas divided by scale).
    """
    
    def __init__(self, template_delta: np.ndarray,
                 process_noise_q: float = 0.01,
                 friction: float = 0.95):
        """
        Args:
            template_delta: Anatomical template [dx, dy] for this point
            process_noise_q: Process noise (lower = more rigid)
            friction: Velocity damping
        """
        self.template = template_delta.copy()
        self.q = process_noise_q
        self.friction = friction
        
        # State [dx, dy, vdx, vdy]
        self.x = np.zeros(4, dtype=np.float64)
        self.x[:2] = template_delta  # Initialize with template
        
        # Covariance - low for position (trust template), high for velocity
        self.P = np.diag([1.0, 1.0, 1e4, 1e4]).astype(np.float64)
        
        # Process noise
        self.Q = np.diag([self.q, self.q, self.q * 2, self.q * 2]).astype(np.float64)
        
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)
        
        self.initialized = False
    
    def reset(self):
        """Reset to template."""
        self.x = np.zeros(4, dtype=np.float64)
        self.x[:2] = self.template
        self.P = np.diag([1.0, 1.0, 1e4, 1e4]).astype(np.float64)
        self.initialized = False
    
    def predict(self, dt: float) -> np.ndarray:
        """Predict next delta."""
        if not self.initialized:
            return self.x[:2].copy()
        
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, self.friction, 0],
            [0, 0, 0, self.friction]
        ], dtype=np.float64)
        
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt
        
        return self.x[:2].copy()
    
    def update(self, measurement: np.ndarray, R: np.ndarray,
               dt: float, q_factor: float = 1.0, confidence: float = 1.0,
               init_conf_threshold: float = 0.5) -> np.ndarray:
        """
        Update with normalized delta measurement.
        
        Args:
            measurement: Observed normalized delta [dx, dy]
            R: Measurement noise covariance [2, 2]
            dt: Time step
            q_factor: Multiplier for process noise Q
            confidence: Measurement confidence (0-1)
            init_conf_threshold: If confidence below this at init, use template
            
        Returns:
            Filtered normalized delta [dx, dy]
        """
        if not self.initialized:
            # Smart init: use template if confidence too low
            if confidence < init_conf_threshold:
                self.x[:2] = self.template  # Use anatomical template
            else:
                self.x[:2] = measurement    # Use measurement
            self.x[2:] = 0
            self.initialized = True
            return self.x[:2].copy()
        
        # Predict with adaptive Q
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, self.friction, 0],
            [0, 0, 0, self.friction]
        ], dtype=np.float64)
        
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q * dt * q_factor
        
        # Update
        y = measurement - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ y
        
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        
        return self.x[:2].copy()
    
    def get_delta(self) -> np.ndarray:
        """Get current normalized delta."""
        return self.x[:2].copy()
    
    def get_predicted_delta(self) -> np.ndarray:
        """Get predicted delta (for voting)."""
        return self.x[:2].copy()


# =============================================================================
# Legacy PointKalmanFilter (kept for compatibility, but not used in new arch)
# =============================================================================

class PointKalmanFilter:
    """
    Simple 2D Kalman filter for a single landmark point.
    DEPRECATED: Kept for backward compatibility only.
    """
    
    def __init__(self, process_noise_q: float = 0.1, 
                 initial_uncertainty_p: float = 100.0,
                 base_measurement_noise_r: float = 1.0):
        self.q = process_noise_q
        self.base_r = base_measurement_noise_r
        self.initial_p = initial_uncertainty_p
        
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * initial_uncertainty_p
        
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)
        
        self.Q = np.eye(4, dtype=np.float64) * process_noise_q
        self.initialized = False
    
    def reset(self):
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * self.initial_p
        self.initialized = False
    
    def predict(self) -> np.ndarray:
        if not self.initialized:
            return self.x[:2]
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]
    
    def update(self, measurement: np.ndarray, confidence: float) -> np.ndarray:
        if not self.initialized:
            self.x[:2] = measurement
            self.x[2:] = 0
            self.initialized = True
            return self.x[:2]
        
        conf_clamped = np.clip(confidence, 0.01, 1.0)
        adaptive_r = self.base_r / conf_clamped
        R = np.eye(2, dtype=np.float64) * adaptive_r
        
        y = measurement - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        
        return self.x[:2]
    
    def get_position(self) -> np.ndarray:
        return self.x[:2].copy()


class FaceLandmarkProcessor:
    """
    Processes HRNet heatmaps to produce stable 5-point ArcFace landmarks.
    
    Architecture: Master-Slave with scale normalization
    - Master filter: tracks face centroid
    - Scale filter: tracks face scale (zoom level)
    - 5 Slave filters: track normalized deltas (shape vectors)
    
    Features:
    - DARK sub-pixel extraction from heatmaps
    - Voting-based centroid fusion (conf^4 weighting)
    - Leverage voting for scale estimation
    - Hockey-stick confidence->R mapping
    - EMA quality gating
    
    Usage:
        processor = FaceLandmarkProcessor(config)
        
        for each frame:
            result = processor.process(heatmaps, crop_info)
            if result.status == LandmarkStatus.READY:
                aligned = align_face(crop_image, result.landmarks_5)
    """
    
    # Hockey-stick R mapping parameters - now instance attributes (see __init__)
    # Allows day/night profile switching
    # R_MIN: Minimum measurement noise - varies by profile (day=0.2, night=1.0)
    # R_K: Exponential factor (constant, determines curve shape)
    
    # Total loss threshold - if all confidences below this, skip frame
    TOTAL_LOSS_THRESHOLD = 0.15
    
    # Voting weight exponent
    CONF_POWER = 4  # weight = conf^4
    
    def __init__(self, config: dict):
        """
        Initialize processor.
        
        Args:
            config: Configuration dict with 'hrnet' and 'landmark_processor' sections
        """
        print("[LANDMARK-DBG] FaceLandmarkProcessor.__init__ starting")
        
        # === Anatomical Template (instance variables, not global) ===
        # Created here to avoid global numpy arrays at module level
        self.template_centroid = np.array([56.0262, 71.9008])
        self.template_scale = 20.8126
        self.template_deltas_norm = np.array([
            [-0.8520, -0.9708],  # left_eye
            [ 0.8411, -0.9801],  # right_eye
            [-0.0000, -0.0079],  # nose
            [-0.6956,  0.9833],  # mouth_left
            [ 0.7065,  0.9755],  # mouth_right
        ])
        self.template_leverage = np.array([1.29, 1.29, 0.01, 1.20, 1.20])
        
        print("[LANDMARK-DBG] Template arrays created as instance variables")
        
        # HRNet config
        hrnet_cfg = config.get('hrnet', {})
        self.heatmap_size = hrnet_cfg.get('heatmap_size', 64)
        self.output_scale = hrnet_cfg.get('output_scale', 0.003781577106565237)
        self.output_zero_point = hrnet_cfg.get('output_zero_point', 12)
        
        # Landmark indices
        indices = hrnet_cfg.get('landmark_indices', {})
        
        # Eye indices (4 corners each)
        self.idx_left_eye = [
            indices.get('left_eye_left_corner', 8),
            indices.get('left_eye_right_corner', 10),
            indices.get('left_eye_top', 12),
            indices.get('left_eye_bottom', 13)
        ]
        self.idx_right_eye = [
            indices.get('right_eye_left_corner', 11),
            indices.get('right_eye_right_corner', 9),
            indices.get('right_eye_top', 14),
            indices.get('right_eye_bottom', 15)
        ]
        
        # Nose - tip only
        self.idx_nose_tip = indices.get('nose_tip', 20)
        
        # Mouth corners
        self.idx_mouth_left = indices.get('mouth_left', 22)
        self.idx_mouth_right = indices.get('mouth_right', 23)
        
        # Processor config
        proc_cfg = config.get('landmark_processor', {})
        self.quality_threshold = proc_cfg.get('quality_threshold', 0.25)
        
        # Time-aware EMA for smooth_scores (confidence)
        # effective_alpha is interpreted at nominal 25fps (40ms frame interval)
        self.smooth_scores_effective_alpha = proc_cfg.get('smooth_scores_effective_alpha', 0.4)
        self.nominal_dt = 0.040  # 40ms = 25fps reference
        # Calculate tau (time constant) from effective_alpha
        # alpha = 1 - exp(-dt / tau) => tau = -dt / ln(1 - alpha)
        if self.smooth_scores_effective_alpha < 1.0:
            self.smooth_scores_tau = -self.nominal_dt / np.log(1.0 - self.smooth_scores_effective_alpha)
        else:
            self.smooth_scores_tau = 0.001  # Near-instant response
        self.last_smooth_scores_timestamp = None
        
        # Timeout config - reset filters if gap > timeout
        self.timeout_threshold = proc_cfg.get('timeout_ms', 200) / 1000.0  # Convert to seconds
        self.timeout_inflation_factor = proc_cfg.get('timeout_inflation_factor', 100.0)  # P multiplier on soft reset
        
        # R_K is constant (curve shape), R_MIN varies by profile
        self.R_K = proc_cfg.get('R_K', 3.5)
        
        # Maneuver detection config (shared between profiles)
        kalman_cfg = proc_cfg.get('kalman', {})
        self.maneuver_threshold_px = kalman_cfg.get('maneuver_threshold_px', 1.5)
        self.maneuver_confidence_gate = kalman_cfg.get('maneuver_confidence_gate', 0.5)
        
        # === DAY/NIGHT PROFILES ===
        # Default day profile (responsive, minimal lag)
        default_day = {
            'master_friction': 0.985,
            'master_process_noise_q': 5.0,
            'maneuver_boost_q': 100.0,
            'R_MIN': 0.2,
            'scale_friction': 0.98,
            'scale_process_noise_q': 1.0,
            'slave_friction': 0.98,
            'slave_process_noise_q': 0.2,
        }
        
        # Default night profile (fast centroid + rigid geometry)
        # Philosophy: Centroid tracks movement, Slaves filter detection errors
        # Scale is compromise - raw HRNet is noisy, but need to track real size changes
        default_night = {
            'master_friction': 0.985,
            'master_process_noise_q': 4.0,
            'maneuver_boost_q': 80.0,
            'R_MIN': 0.3,
            'scale_friction': 0.97,
            'scale_process_noise_q': 0.5,
            'slave_friction': 0.92,
            'slave_process_noise_q': 0.05,
        }
        
        # Load profiles from config (with defaults)
        day_cfg = proc_cfg.get('kalman_day', {})
        night_cfg = proc_cfg.get('kalman_night', {})
        
        self.day_params = {k: day_cfg.get(k, v) for k, v in default_day.items()}
        self.night_params = {k: night_cfg.get(k, v) for k, v in default_night.items()}
        
        # Current profile state (None = not yet set)
        self.current_is_night: Optional[bool] = None
        
        # Initialize R_MIN (will be set by update_tracking_params on first process())
        self.R_MIN = self.day_params['R_MIN']  # Default to day
        
        # Store base Q values for maneuver boosting (will be updated by profile)
        self.master_q_base = self.day_params['master_process_noise_q']
        self.maneuver_boost_q = self.day_params['maneuver_boost_q']
        
        # Pose gate config
        pose_cfg = proc_cfg.get('pose_gate', {})
        self.pose_gate_enabled = pose_cfg.get('enabled', True)
        self.yaw_threshold = pose_cfg.get('yaw_threshold_deg', 30.0)
        self.pitch_threshold = pose_cfg.get('pitch_threshold_deg', 25.0)
        self.pose_hysteresis = pose_cfg.get('hysteresis_deg', 3.0)
        
        # Time-aware EMA for pose (yaw/pitch)
        # effective_alpha is interpreted at nominal 25fps (40ms frame interval)
        self.pose_ema_effective_alpha = pose_cfg.get('ema_alpha', 0.4)
        # Calculate tau from effective_alpha (reuse nominal_dt from smooth_scores)
        if self.pose_ema_effective_alpha < 1.0:
            self.pose_tau = -self.nominal_dt / np.log(1.0 - self.pose_ema_effective_alpha)
        else:
            self.pose_tau = 0.001  # Near-instant response
        self.last_pose_timestamp = None
        
        # Pose EMA state
        self.yaw_smooth = 0.0
        self.pitch_smooth = 0.0
        self.pose_valid = True  # Schmitt Trigger state
        
        # Adaptive stiffness config - slave Q depends on |yaw|
        stiff_cfg = proc_cfg.get('adaptive_stiffness', {})
        self.adaptive_stiffness_enabled = stiff_cfg.get('enabled', True)
        self.adaptive_stiffness_yaw_threshold = stiff_cfg.get('yaw_threshold_deg', 15.0)
        self.adaptive_stiffness_boost = stiff_cfg.get('boost_factor', 5.0)
        
        # Smart init config - use template if confidence too low
        self.init_confidence_threshold = proc_cfg.get('init_confidence_threshold', 0.5)
        
        # === Master-Slave Architecture ===
        # Initialize with DAY profile parameters (will be updated by first process() call)
        
        # Master filter: tracks centroid in global coordinates
        self.master_filter = MasterKalmanFilter(
            process_noise_q=self.day_params['master_process_noise_q'],
            friction=self.day_params['master_friction']
        )
        
        # Scale filter: tracks face size
        self.scale_filter = ScaleKalmanFilter(
            process_noise_q=self.day_params['scale_process_noise_q'],
            friction=self.day_params['scale_friction']
        )
        
        # 5 Slave filters: track normalized deltas
        # Order: left_eye, right_eye, nose, mouth_left, mouth_right
        self.slave_filters = [
            SlaveKalmanFilter(
                template_delta=self.template_deltas_norm[i],
                process_noise_q=self.day_params['slave_process_noise_q'],
                friction=self.day_params['slave_friction']
            )
            for i in range(5)
        ]
        
        # Legacy - keep for backward compatibility but not used
        self.kalman_filters = self.slave_filters
        
        # EMA smooth scores for quality gating
        self.smooth_scores = np.full(5, self.quality_threshold, dtype=np.float64)
        self.ema_initialized = False
        
        # Timestamps
        self.last_timestamp: Optional[float] = None
        self.last_crop_info: Optional[CropInfo] = None
        
        print(f"[LANDMARK] Initialized with DAY profile defaults")
        print(f"[LANDMARK] DAY:   Q={self.day_params['master_process_noise_q']}, friction={self.day_params['master_friction']}, R_MIN={self.day_params['R_MIN']}")
        print(f"[LANDMARK] NIGHT: Q={self.night_params['master_process_noise_q']}, friction={self.night_params['master_friction']}, R_MIN={self.night_params['R_MIN']}")
    
    def reset(self):
        """Reset all filters. Call when tracker is lost/recreated."""
        self.master_filter.reset()
        self.scale_filter.reset()
        for sf in self.slave_filters:
            sf.reset()
        
        # Reset EMA to threshold value (not zero)
        self.smooth_scores = np.full(5, self.quality_threshold, dtype=np.float64)
        self.ema_initialized = False
        self.last_timestamp = None
        self.last_crop_info = None
        self.last_smooth_scores_timestamp = None
        
        # Reset pose state
        self.yaw_smooth = 0.0
        self.pitch_smooth = 0.0
        self.pose_valid = True
        self.last_pose_timestamp = None
    
    def update_tracking_params(self, time_of_day: str):
        """
        Switch between DAY and NIGHT tracking profiles WITHOUT resetting filter state.
        Preserves position, velocity, and covariance - only changes filter parameters.
        
        TWILIGHT is treated as NIGHT (conservative approach for variable lighting).
        
        Args:
            time_of_day: 'day', 'night', or 'twilight'
        """
        is_night = (time_of_day in ('night', 'twilight'))
        
        # Early exit if no change
        if self.current_is_night == is_night:
            return
        
        params = self.night_params if is_night else self.day_params
        profile_name = 'NIGHT' if is_night else 'DAY'
        
        # === Update R_MIN (used in _confidence_to_R) ===
        self.R_MIN = params['R_MIN']
        
        # === Update Master filter (preserve P and x!) ===
        new_master_q = params['master_process_noise_q']
        self.master_filter.q = new_master_q
        self.master_filter.Q = np.diag([
            new_master_q, new_master_q, 
            new_master_q * 2, new_master_q * 2
        ]).astype(np.float64)
        self.master_filter.friction = params['master_friction']
        
        # Update maneuver detection params
        self.maneuver_boost_q = params['maneuver_boost_q']
        self.master_q_base = new_master_q  # IMPORTANT: for q_factor calculation
        
        # === Update Scale filter ===
        new_scale_q = params['scale_process_noise_q']
        self.scale_filter.q = new_scale_q
        self.scale_filter.Q = np.diag([
            new_scale_q, new_scale_q * 2
        ]).astype(np.float64)
        self.scale_filter.friction = params['scale_friction']
        
        # === Update Slave filters (all 5) ===
        new_slave_q = params['slave_process_noise_q']
        new_slave_friction = params['slave_friction']
        for slave in self.slave_filters:
            slave.q = new_slave_q
            slave.Q = np.diag([
                new_slave_q, new_slave_q,
                new_slave_q * 2, new_slave_q * 2
            ]).astype(np.float64)
            slave.friction = new_slave_friction
        
        # Remember current state
        self.current_is_night = is_night
        
        print(f"[LANDMARK] Profile switched to {profile_name}: "
              f"Q={new_master_q}, friction={params['master_friction']:.3f}, "
              f"R_MIN={self.R_MIN}, maneuver_boost={self.maneuver_boost_q}")
    
    def _confidence_to_R(self, confidence: float) -> float:
        """
        Map confidence to measurement noise R using hockey-stick curve.
        
        R = R_min * exp(k * (1 - confidence))
        
        At conf=1.0: R = 0.5 (trust measurement)
        At conf=0.5: R ≈ 8.6 (moderate filtering)
        At conf=0.0: R ≈ 150 (ignore measurement)
        """
        return self.R_MIN * np.exp(self.R_K * (1.0 - confidence))
    
    def _extract_point_from_heatmap(self, heatmap: np.ndarray) -> Tuple[float, float, float]:
        """
        Extract point position and confidence from single heatmap using DARK method.
        
        DARK (Distribution-Aware Coordinate Representation):
        - Transforms Gaussian heatmap to parabola via log
        - Uses Taylor expansion (Hessian + Gradient) for sub-pixel refinement
        - Achieves sub-pixel accuracy (~0.1px error vs ~0.5px for argmax)
        
        Args:
            heatmap: Single heatmap [64, 64] after dequantization
            
        Returns:
            (x, y, confidence) in heatmap coordinates (0-64)
        """
        # Argmax to find peak
        flat_idx = np.argmax(heatmap)
        y_i, x_i = divmod(flat_idx, self.heatmap_size)
        
        # Raw confidence is the peak value
        confidence = float(heatmap[y_i, x_i])
        
        # Check if we can extract 3x3 patch (not on edge)
        if (x_i < 1 or x_i >= self.heatmap_size - 1 or 
            y_i < 1 or y_i >= self.heatmap_size - 1):
            # Edge case - return integer coordinates
            return float(x_i), float(y_i), confidence
        
        # Extract 3x3 patch around peak
        patch = heatmap[y_i-1:y_i+2, x_i-1:x_i+2].astype(np.float64)
        
        # Apply log transform (Gaussian -> Parabola)
        # Add epsilon to avoid log(0)
        eps = 1e-6
        patch_log = np.log(np.maximum(patch, eps))
        
        # Calculate gradient (first derivative)
        # Central differences
        dx = (patch_log[1, 2] - patch_log[1, 0]) / 2.0
        dy = (patch_log[2, 1] - patch_log[0, 1]) / 2.0
        
        # Calculate Hessian (second derivative matrix)
        dxx = patch_log[1, 2] - 2.0 * patch_log[1, 1] + patch_log[1, 0]
        dyy = patch_log[2, 1] - 2.0 * patch_log[1, 1] + patch_log[0, 1]
        dxy = (patch_log[2, 2] - patch_log[2, 0] - patch_log[0, 2] + patch_log[0, 0]) / 4.0
        
        # Hessian matrix
        # H = [[dxx, dxy],
        #      [dxy, dyy]]
        
        # Check if Hessian is invertible (det != 0)
        det = dxx * dyy - dxy * dxy
        
        if abs(det) < 1e-6:
            # Singular Hessian - fall back to integer coordinates
            return float(x_i), float(y_i), confidence
        
        # Newton's method: delta = -H^(-1) * G
        # H^(-1) = (1/det) * [[dyy, -dxy], [-dxy, dxx]]
        inv_det = 1.0 / det
        delta_x = -inv_det * (dyy * dx - dxy * dy)
        delta_y = -inv_det * (-dxy * dx + dxx * dy)
        
        # Clamp to [-0.5, 0.5] to avoid jumping to adjacent pixels
        delta_x = np.clip(delta_x, -0.5, 0.5)
        delta_y = np.clip(delta_y, -0.5, 0.5)
        
        # Final sub-pixel coordinates
        x_refined = float(x_i) + delta_x
        y_refined = float(y_i) + delta_y
        
        return x_refined, y_refined, confidence
    
    def _heatmap_to_crop_coords(self, x_hm: float, y_hm: float, 
                                 crop_info: CropInfo) -> Tuple[float, float]:
        """
        Convert heatmap coordinates to crop coordinates.
        
        Handles square padding: when crop is not square, it's padded with black bars
        to make a square before resize to 256x256. This function reverses that process.
        
        Pipeline:
            Original crop (W×H) → Padded square (S×S) → Resize (256×256) → Heatmap (64×64)
        
        Reverse:
            Heatmap (64×64) → 256×256 → Padded (S×S) → Crop coords (remove padding offset)
        
        Args:
            x_hm, y_hm: Position in heatmap space (0-64)
            crop_info: CropInfo with width, height, and padding info
            
        Returns:
            (x, y) in original crop coordinates
        """
        crop_width = crop_info.width
        crop_height = crop_info.height
        
        # Determine padded size (square dimension)
        if crop_info.padded_size > 0:
            padded_size = crop_info.padded_size
            pad_x = crop_info.pad_x
            pad_y = crop_info.pad_y
        else:
            # Fallback: calculate padding ourselves
            padded_size = max(crop_width, crop_height)
            pad_x = (padded_size - crop_width) // 2
            pad_y = (padded_size - crop_height) // 2
        
        # Step 1: Heatmap (64×64) → 256×256
        x_256 = (x_hm + 0.5) * 256.0 / self.heatmap_size
        y_256 = (y_hm + 0.5) * 256.0 / self.heatmap_size
        
        # Step 2: 256×256 → Padded square (S×S)
        x_padded = x_256 * padded_size / 256.0
        y_padded = y_256 * padded_size / 256.0
        
        # Step 3: Padded square → Original crop coords (subtract padding offset)
        x_crop = x_padded - pad_x
        y_crop = y_padded - pad_y
        
        return x_crop, y_crop
    
    def _crop_to_global_coords(self, x_crop: float, y_crop: float,
                                crop_info: CropInfo) -> Tuple[float, float]:
        """Convert crop coordinates to global frame coordinates."""
        return x_crop + crop_info.x, y_crop + crop_info.y
    
    def _global_to_crop_coords(self, x_global: float, y_global: float,
                                crop_info: CropInfo) -> Tuple[float, float]:
        """Convert global frame coordinates back to crop coordinates."""
        return x_global - crop_info.x, y_global - crop_info.y
    
    def _estimate_pose(self, raw_points: np.ndarray) -> Tuple[float, float]:
        """
        Estimate head pose (yaw, pitch) from 5 raw landmark points.
        
        Points order: [left_eye, right_eye, nose, mouth_left, mouth_right]
        
        Yaw: nose offset from eye center / eye distance
        Pitch: nose-to-eye distance ratio vs template
        
        Args:
            raw_points: [5, 2] raw landmark coordinates
            
        Returns:
            (yaw_deg, pitch_deg) - negative yaw = left, negative pitch = down
        """
        left_eye = raw_points[0]
        right_eye = raw_points[1]
        nose = raw_points[2]
        
        # Eye geometry
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        eye_center_y = (left_eye[1] + right_eye[1]) / 2
        eye_distance = np.linalg.norm(right_eye - left_eye)
        
        if eye_distance < 1.0:
            return 0.0, 0.0  # Avoid division by zero
        
        # Yaw: nose horizontal offset from eye center
        nose_offset_x = nose[0] - eye_center_x
        yaw_rad = np.arctan2(nose_offset_x, eye_distance)
        yaw_deg = np.degrees(yaw_rad)
        
        # Pitch: nose vertical position relative to eyes
        # Template ratio: nose_y_offset / eye_distance ≈ 0.57 for frontal face
        # (derived from template_deltas_norm)
        template_nose_ratio = 0.57
        
        nose_offset_y = nose[1] - eye_center_y
        actual_ratio = nose_offset_y / eye_distance
        
        # Deviation from expected ratio indicates pitch
        # Positive deviation = nose further down = head tilted up
        # Negative deviation = nose closer to eyes = head tilted down
        ratio_diff = actual_ratio - template_nose_ratio
        pitch_deg = np.degrees(np.arctan(ratio_diff)) * 1.5  # Scale factor for sensitivity
        
        return float(yaw_deg), float(pitch_deg)
    
    def process(self, heatmaps_raw: np.ndarray, crop_info: CropInfo) -> LandmarkResult:
        """
        Process heatmaps and return stabilized landmarks.
        
        Uses Master-Slave architecture:
        1. Extract raw points with DARK sub-pixel refinement
        2. Voting-based centroid estimation (conf^4 weights)
        3. Leverage voting for scale estimation
        4. Detect maneuvers (large movement + high confidence)
        5. Update Master (centroid), Scale, and Slave (deltas) filters
        6. Reconstruct final points: point = centroid + delta * scale
        
        Args:
            heatmaps_raw: Raw uint8 heatmaps [29, 64, 64] from HRNet
            crop_info: Position and size of crop in original frame
            
        Returns:
            LandmarkResult with status, landmarks (if ready), and quality info
        """
        try:
            # Convert GStreamer PTS from nanoseconds to seconds
            timestamp = crop_info.timestamp / 1e9
            
            # Update tracking profile based on time of day (day/night/twilight)
            # This is a no-op if profile hasn't changed
            self.update_tracking_params(crop_info.time_of_day)
            
            # Calculate dt with timeout check
            if self.last_timestamp is not None:
                dt = timestamp - self.last_timestamp
                
                # Timeout check - apply covariance inflation instead of hard reset
                if dt > self.timeout_threshold:
                    print(f"[LANDMARK] Timeout detected (dt={dt*1000:.0f}ms > {self.timeout_threshold*1000:.0f}ms) - inflating P")
                    # Soft reset: inflate covariance matrices instead of zeroing velocity
                    # This makes filter "uncertain" about position but preserves momentum
                    self.master_filter.P *= self.timeout_inflation_factor
                    self.scale_filter.P *= self.timeout_inflation_factor
                    for slave in self.slave_filters:
                        slave.P *= self.timeout_inflation_factor
                    dt = np.clip(dt, 0.001, 0.5)  # Allow larger dt after timeout
                else:
                    dt = np.clip(dt, 0.001, 0.2)
            else:
                dt = 0.04  # Default 25 FPS
            
            # Dequantize heatmaps
            heatmaps = self.output_scale * (heatmaps_raw.astype(np.float32) - self.output_zero_point)
            
            # Extract raw points and confidences
            raw_points_crop = []  # 5 points in crop coordinates
            raw_confidences = []  # 5 confidences
            
            # 1. Left eye - geometric center of 4 corners
            left_eye_points = []
            left_eye_confs = []
            for idx in self.idx_left_eye:
                x_hm, y_hm, conf = self._extract_point_from_heatmap(heatmaps[idx])
                x_crop, y_crop = self._heatmap_to_crop_coords(x_hm, y_hm, crop_info)
                left_eye_points.append((x_crop, y_crop))
                left_eye_confs.append(conf)
            
            left_eye_x = np.mean([p[0] for p in left_eye_points])
            left_eye_y = np.mean([p[1] for p in left_eye_points])
            left_eye_conf = np.mean(left_eye_confs)
            raw_points_crop.append((left_eye_x, left_eye_y))
            raw_confidences.append(left_eye_conf)
            
            # 2. Right eye - geometric center of 4 corners
            right_eye_points = []
            right_eye_confs = []
            for idx in self.idx_right_eye:
                x_hm, y_hm, conf = self._extract_point_from_heatmap(heatmaps[idx])
                x_crop, y_crop = self._heatmap_to_crop_coords(x_hm, y_hm, crop_info)
                right_eye_points.append((x_crop, y_crop))
                right_eye_confs.append(conf)
            
            right_eye_x = np.mean([p[0] for p in right_eye_points])
            right_eye_y = np.mean([p[1] for p in right_eye_points])
            right_eye_conf = np.mean(right_eye_confs)
            raw_points_crop.append((right_eye_x, right_eye_y))
            raw_confidences.append(right_eye_conf)
            
            # 3. Nose - tip only (no averaging!)
            x_hm, y_hm, nose_conf = self._extract_point_from_heatmap(heatmaps[self.idx_nose_tip])
            nose_x, nose_y = self._heatmap_to_crop_coords(x_hm, y_hm, crop_info)
            raw_points_crop.append((nose_x, nose_y))
            raw_confidences.append(nose_conf)
            
            # 4. Mouth left
            x_hm, y_hm, ml_conf = self._extract_point_from_heatmap(heatmaps[self.idx_mouth_left])
            ml_x, ml_y = self._heatmap_to_crop_coords(x_hm, y_hm, crop_info)
            raw_points_crop.append((ml_x, ml_y))
            raw_confidences.append(ml_conf)
            
            # 5. Mouth right
            x_hm, y_hm, mr_conf = self._extract_point_from_heatmap(heatmaps[self.idx_mouth_right])
            mr_x, mr_y = self._heatmap_to_crop_coords(x_hm, y_hm, crop_info)
            raw_points_crop.append((mr_x, mr_y))
            raw_confidences.append(mr_conf)
            
            raw_confidences = np.array(raw_confidences, dtype=np.float64)
            raw_points_crop = np.array(raw_points_crop, dtype=np.float64)
            
            # Convert to global coordinates
            raw_points_global = np.zeros((5, 2), dtype=np.float64)
            for i, (x_crop, y_crop) in enumerate(raw_points_crop):
                x_global, y_global = self._crop_to_global_coords(x_crop, y_crop, crop_info)
                raw_points_global[i] = [x_global, y_global]
            
            # === Total Loss Check ===
            if np.max(raw_confidences) < self.TOTAL_LOSS_THRESHOLD:
                # All points unreliable - skip frame entirely
                return LandmarkResult(
                    status=LandmarkStatus.SKIPPED_TOTAL_LOSS,
                    landmarks_5=None,
                    confidences_5=raw_confidences,
                    smooth_scores=self.smooth_scores.copy(),
                    min_smooth_score=0.0
                )
            
            # === Voting-based Centroid Estimation ===
            # Each point votes for centroid position using its predicted delta
            # C_hypothesis_i = Point_raw_i - (Delta_predicted_i * Scale_current)
            
            current_scale = self.scale_filter.get_scale()
            
            # Compute voting weights: w_i = conf_i ^ 4
            weights = np.power(np.clip(raw_confidences, 0.0, 1.0), self.CONF_POWER)
            total_weight = weights.sum()
            
            if total_weight < 1e-6:
                # Fallback if all weights near zero
                total_weight = 1.0
                weights = np.ones(5) / 5.0
            
            # Get predicted deltas from slave filters
            predicted_deltas = np.array([sf.get_predicted_delta() for sf in self.slave_filters])
            
            # Centroid hypotheses from each point
            centroid_hypotheses = raw_points_global - predicted_deltas * current_scale
            
            # Weighted average of hypotheses
            centroid_voting = np.average(centroid_hypotheses, axis=0, weights=weights)
            
            # === Voting-based Scale Estimation ===
            # S_hypothesis_i = |Point_raw_i - Centroid_voting| / |Delta_predicted_i|
            # Weight includes leverage (distance from center)
            
            scale_hypotheses = []
            scale_weights = []
            
            for i in range(5):
                delta_norm = np.linalg.norm(predicted_deltas[i])
                if delta_norm > 0.01:  # Skip nose (very small delta)
                    point_dist = np.linalg.norm(raw_points_global[i] - centroid_voting)
                    scale_hyp = point_dist / delta_norm
                    
                    # Weight = conf^4 * leverage (delta magnitude)
                    leverage = self.template_leverage[i]
                    w = weights[i] * leverage
                    
                    scale_hypotheses.append(scale_hyp)
                    scale_weights.append(w)
            
            if scale_hypotheses:
                scale_weights = np.array(scale_weights)
                scale_voting = np.average(scale_hypotheses, weights=scale_weights)
            else:
                scale_voting = current_scale  # Fallback to current
            
            # === Maneuver Detection ===
            # Detect large movement + high confidence = real head turn (not noise)
            avg_conf = np.average(raw_confidences, weights=weights)
            
            # Get predicted centroid (without modifying filter state)
            predicted_centroid = self.master_filter.predict_only(timestamp)
            
            # Innovation error = distance between prediction and measurement
            innovation_error = np.linalg.norm(centroid_voting - predicted_centroid)
            
            # Maneuver = large error AND high confidence (trust the measurement)
            is_maneuver = (innovation_error > self.maneuver_threshold_px) and (avg_conf > self.maneuver_confidence_gate)
            
            # Compute q_factor
            if is_maneuver:
                # Boost Q to reduce lag during fast movements
                q_factor = self.maneuver_boost_q / self.master_q_base
            else:
                q_factor = 1.0
            
            # === Update Master Filter (Centroid) ===
            # Compute R from average confidence (hockey-stick curve)
            centroid_R_scalar = self._confidence_to_R(avg_conf)
            centroid_R = np.eye(2, dtype=np.float64) * centroid_R_scalar
            
            filtered_centroid = self.master_filter.update(
                centroid_voting, centroid_R, timestamp, q_factor
            )
            
            # === Update Scale Filter ===
            scale_R = self._confidence_to_R(avg_conf) * 0.1  # Scale is more stable
            filtered_scale = self.scale_filter.update(scale_voting, scale_R, timestamp, q_factor)
            
            # === Update Slave Filters (Normalized Deltas) ===
            filtered_deltas = np.zeros((5, 2), dtype=np.float64)
            
            # Adaptive stiffness: compute slave q_factor based on |yaw|
            # Use yaw_smooth from previous frame (before current frame's pose estimation)
            if self.adaptive_stiffness_enabled and abs(self.yaw_smooth) > self.adaptive_stiffness_yaw_threshold:
                slave_q_factor = q_factor * self.adaptive_stiffness_boost
            else:
                slave_q_factor = q_factor
            
            for i in range(5):
                # Compute observed normalized delta
                if filtered_scale > 0.1:
                    observed_delta = (raw_points_global[i] - filtered_centroid) / filtered_scale
                else:
                    observed_delta = predicted_deltas[i]  # Fallback
                
                # Compute R from confidence
                R_scalar = self._confidence_to_R(raw_confidences[i])
                R = np.eye(2, dtype=np.float64) * R_scalar
                
                # Update slave filter with adaptive Q and smart init
                filtered_deltas[i] = self.slave_filters[i].update(
                    observed_delta, R, dt, slave_q_factor,
                    confidence=raw_confidences[i],
                    init_conf_threshold=self.init_confidence_threshold
                )
            
            # === Reconstruct Final Points ===
            # Point_final = Centroid_filtered + Delta_filtered * Scale_filtered
            filtered_points_global = filtered_centroid + filtered_deltas * filtered_scale
            
            # Update EMA smooth scores (time-aware)
            if not self.ema_initialized:
                self.smooth_scores = raw_confidences.copy()
                self.ema_initialized = True
                self.last_smooth_scores_timestamp = timestamp
            else:
                # Time-aware EMA: longer dt = stronger update
                if self.last_smooth_scores_timestamp is not None:
                    dt_smooth = timestamp - self.last_smooth_scores_timestamp
                    dt_smooth = max(dt_smooth, 0.001)  # Safety clamp
                    decay = np.exp(-dt_smooth / self.smooth_scores_tau)
                    effective_alpha = 1.0 - decay
                else:
                    effective_alpha = self.smooth_scores_effective_alpha
                
                self.smooth_scores = (effective_alpha * raw_confidences + 
                                      (1 - effective_alpha) * self.smooth_scores)
                self.last_smooth_scores_timestamp = timestamp
            
            # Quality gate check
            min_smooth_score = float(np.min(self.smooth_scores))
            
            if min_smooth_score < self.quality_threshold:
                # Quality too low - skip this frame
                self.last_timestamp = timestamp
                return LandmarkResult(
                    status=LandmarkStatus.SKIPPED_LOW_QUALITY,
                    landmarks_5=None,
                    confidences_5=raw_confidences,
                    smooth_scores=self.smooth_scores.copy(),
                    min_smooth_score=min_smooth_score
                )
            
            # Quality OK - convert filtered points back to crop coordinates
            landmarks_5 = np.zeros((5, 2), dtype=np.float32)
            for i in range(5):
                x_crop, y_crop = self._global_to_crop_coords(
                    filtered_points_global[i, 0], 
                    filtered_points_global[i, 1], 
                    crop_info
                )
                landmarks_5[i] = [x_crop, y_crop]
            
            # === Pose Gate ===
            # Estimate pose from raw points (not filtered) for fast response
            yaw_raw, pitch_raw = self._estimate_pose(raw_points_crop)
            
            # Time-aware EMA smooth pose
            if self.last_pose_timestamp is not None:
                dt_pose = timestamp - self.last_pose_timestamp
                dt_pose = max(dt_pose, 0.001)  # Safety clamp
                decay = np.exp(-dt_pose / self.pose_tau)
                effective_alpha = 1.0 - decay
            else:
                effective_alpha = self.pose_ema_effective_alpha
            
            self.yaw_smooth = effective_alpha * yaw_raw + (1 - effective_alpha) * self.yaw_smooth
            self.pitch_smooth = effective_alpha * pitch_raw + (1 - effective_alpha) * self.pitch_smooth
            self.last_pose_timestamp = timestamp
            
            # Schmitt Trigger for pose validity
            if self.pose_gate_enabled:
                if self.pose_valid:
                    # Currently valid - check if exceeded threshold
                    if abs(self.yaw_smooth) > self.yaw_threshold or abs(self.pitch_smooth) > self.pitch_threshold:
                        self.pose_valid = False
                else:
                    # Currently invalid - check if returned below threshold-hysteresis
                    yaw_return = self.yaw_threshold - self.pose_hysteresis
                    pitch_return = self.pitch_threshold - self.pose_hysteresis
                    if abs(self.yaw_smooth) < yaw_return and abs(self.pitch_smooth) < pitch_return:
                        self.pose_valid = True
                
                if not self.pose_valid:
                    self.last_timestamp = timestamp
                    self.last_crop_info = crop_info
                    return LandmarkResult(
                        status=LandmarkStatus.SKIPPED_POSE,
                        landmarks_5=landmarks_5,  # Still return landmarks for debugging
                        confidences_5=raw_confidences,
                        smooth_scores=self.smooth_scores.copy(),
                        min_smooth_score=min_smooth_score,
                        yaw_deg=self.yaw_smooth,
                        pitch_deg=self.pitch_smooth
                    )
            
            # Store state
            self.last_timestamp = timestamp
            self.last_crop_info = crop_info
            
            return LandmarkResult(
                status=LandmarkStatus.READY,
                landmarks_5=landmarks_5,
                confidences_5=raw_confidences,
                smooth_scores=self.smooth_scores.copy(),
                min_smooth_score=min_smooth_score,
                yaw_deg=self.yaw_smooth,
                pitch_deg=self.pitch_smooth
            )
            
        except Exception as e:
            # Processing error - return error status
            import traceback
            traceback.print_exc()
            return LandmarkResult(
                status=LandmarkStatus.ERROR,
                landmarks_5=None,
                confidences_5=None,
                smooth_scores=self.smooth_scores.copy(),
                min_smooth_score=0.0
            )
    
    def get_stats(self) -> Dict:
        """Get processor statistics."""
        return {
            'ema_initialized': self.ema_initialized,
            'smooth_scores': self.smooth_scores.tolist(),
            'master_initialized': self.master_filter.initialized,
            'scale': self.scale_filter.get_scale(),
            'slave_initialized': [sf.initialized for sf in self.slave_filters],
            'quality_threshold': self.quality_threshold
        }
