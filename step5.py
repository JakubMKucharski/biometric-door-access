#!/usr/bin/env python3
"""
Step 5: Face Detection + HRNet Landmarks + ArcFace Alignment
Platform: Qualcomm QCS6490 / Adreno 643 / Hexagon 693

Architecture: Three Isolated Pipelines with HRNet Landmark Detection
- Pipeline A: RTSP -> Display (split-view) + H.264 distribution
              OR RTSP -> H.264 distribution only (headless mode)
- Pipeline B: H.264 -> Decode -> ML Inference (face detection on HTP)
- Pipeline C: H.264 -> Decode -> GPU Undistort -> Face Crop -> HRNet -> ArcFace Align

Headless Mode Support:
- Automatically detects HDMI display via LT9611 bridge logs in dmesg
- Runs without display (no glimagesink, no OSD) when HDMI disconnected
- Monitors HDMI hot-plug and restarts with appropriate mode on change
- Exit code 42 indicates restart requested due to display change

HRNet wrapper runs as daemon process for NPU-accelerated landmark inference.
Aligned 112x112 faces are saved to ALIGNED folder for ArcFace recognition.

Press 'q' + Enter to stop.
"""

import os
import sys
import time
import select
import signal
import queue
import json
import hashlib
import struct
import subprocess
import math
import re
import numpy as np
from threading import Thread, Event, Lock, Timer
from datetime import datetime
from glob import glob
from typing import Optional

# OpenCV for face crop processing
import cv2

# HRNet inference module
from hrnet_inference import HRNetInference

# ArcFace inference module
from arcface_inference import ArcFaceInference

# Face landmark processor with Kalman and EMA
from face_landmark_processor import FaceLandmarkProcessor, LandmarkStatus, CropInfo

# Biometric Pool Manager (new adaptive pattern system)
from biometric_pool_manager import BiometricPoolManager

# Biometric Pool Integrity (SHA-256 checksums, dual backup, boot verification)
from pool_integrity import PoolIntegrityManager

# Door Access Controller (backlight + door signal)
from door_access_controller import DoorAccessController

# SwitchBot Lock Ultra Controller
from switchbot_lock import SwitchBotAccessController

import gc

os.environ.setdefault('XDG_RUNTIME_DIR', '/dev/socket/weston')
os.environ.setdefault('WAYLAND_DISPLAY', 'wayland-1')
os.environ.setdefault('GST_GL_PLATFORM', 'egl')
os.environ.setdefault('GST_GL_API', 'gles2')

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# ============================================================================
# CONFIGURATION LOADER
# ============================================================================

def load_config():
    """Load configuration from config.yaml. Exit if not found."""
    import yaml
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'config.yaml')
    
    if not os.path.exists(config_path):
        print(f"[FATAL] Configuration file not found: {config_path}")
        sys.exit(1)
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"[OK] Loaded configuration from {config_path}")
        return config
    except Exception as e:
        print(f"[FATAL] Error loading config.yaml: {e}")
        sys.exit(1)

_config = load_config()

# ============================================================================
# SET SYSTEM TIMEZONE FROM CONFIG (before any timestamps are generated)
# ============================================================================
def _set_system_timezone():
    """Set system timezone from config.yaml sun_time.timezone field.
    Creates symlink /etc/localtime -> /usr/share/zoneinfo/<timezone>.
    This ensures correct timestamps in logs, pool.json, SunTimeClassifier, etc.
    """
    tz = _config.get('sun_time', {}).get('timezone', None)
    if tz is None:
        return  # No timezone configured — keep system default

    zoneinfo_path = f'/usr/share/zoneinfo/{tz}'
    localtime_path = '/etc/localtime'

    if not os.path.exists(zoneinfo_path):
        print(f"[TIMEZONE] WARNING: {zoneinfo_path} not found, skipping")
        return

    try:
        # Check if already correct
        if os.path.islink(localtime_path) and os.readlink(localtime_path) == zoneinfo_path:
            print(f"[TIMEZONE] Already set: {tz}")
            return

        # Remove existing and create new symlink
        if os.path.exists(localtime_path) or os.path.islink(localtime_path):
            os.remove(localtime_path)
        os.symlink(zoneinfo_path, localtime_path)

        # Force Python to re-read timezone
        import time
        time.tzset()

        print(f"[TIMEZONE] Set to: {tz}")
    except PermissionError:
        print(f"[TIMEZONE] WARNING: No permission to set timezone (not root?)")
    except Exception as e:
        print(f"[TIMEZONE] WARNING: Failed to set timezone: {e}")

_set_system_timezone()

def get_cfg(section, key):
    """Get configuration value. Raises error if not found."""
    if section not in _config:
        raise KeyError(f"Missing config section: {section}")
    if key not in _config[section]:
        raise KeyError(f"Missing config key: {section}.{key}")
    return _config[section][key]

def get_cfg_default(section, key, default):
    """Get configuration value with default if not found."""
    if section not in _config:
        return default
    if key not in _config[section]:
        return default
    return _config[section][key]

# ============================================================================
# LOAD ALL PARAMETERS FROM CONFIG
# ============================================================================

# Camera
RTSP_URL = get_cfg('camera', 'rtsp_url')
WIDTH = get_cfg('camera', 'width')
HEIGHT = get_cfg('camera', 'height')
LATENCY = get_cfg('camera', 'latency_ms')

# RTSP connection stability settings
RTSP_PROTOCOLS = get_cfg_default('camera', 'protocols', 'tcp')
RTSP_TIMEOUT_US = get_cfg_default('camera', 'timeout_us', 5000000)
RTSP_TCP_TIMEOUT_US = get_cfg_default('camera', 'tcp_timeout_us', 5000000)
RTSP_RETRY = get_cfg_default('camera', 'retry', 5)
RTSP_DO_RETRANSMISSION = get_cfg_default('camera', 'do_retransmission', True)

# Distortion
DISTORTION_MODEL = get_cfg_default('distortion', 'model', 'brown_conrady')
FOV_DEGREES = get_cfg_default('distortion', 'fov_degrees', 131)
K1 = get_cfg('distortion', 'k1')
K2 = get_cfg('distortion', 'k2')
K3 = get_cfg('distortion', 'k3')
K4 = get_cfg_default('distortion', 'k4', 0.0)  # Kannala-Brandt 4th coefficient
CENTER_X = get_cfg('distortion', 'center_x')
CENTER_Y = get_cfg('distortion', 'center_y')
FX = get_cfg_default('distortion', 'fx', 0.5)
FY = get_cfg_default('distortion', 'fy', 0.5)
OPTIMAL_SCALE = get_cfg('distortion', 'optimal_scale')

# Color
SATURATION = get_cfg('color', 'saturation')
EXPOSURE = get_cfg('color', 'exposure')
BRIGHTNESS = get_cfg('color', 'brightness')
CONTRAST = get_cfg('color', 'contrast')
GAMMA = get_cfg('color', 'gamma')
BT601_TO_FULL = get_cfg('color', 'bt601_to_full')

# Inference / Model
CROP_ALIGNMENT = get_cfg('inference', 'crop_alignment')
MODEL_PATH = get_cfg('inference', 'model_path')
QNN_DELEGATE_PATH = get_cfg('inference', 'delegate_path')
MODEL_INPUT_WIDTH = get_cfg('inference', 'input_width')
MODEL_INPUT_HEIGHT = get_cfg('inference', 'input_height')
MODEL_STRIDE = get_cfg('inference', 'stride')
DETECTION_THRESHOLD = get_cfg('inference', 'detection_threshold')
NMS_IOU_THRESHOLD = get_cfg('inference', 'nms_iou_threshold')

# Quantization parameters
HEATMAP_SCALE = get_cfg('quantization', 'heatmap_scale')
HEATMAP_ZERO_POINT = get_cfg('quantization', 'heatmap_zero_point')
BBOX_SCALE = get_cfg('quantization', 'bbox_scale')
BBOX_ZERO_POINT = get_cfg('quantization', 'bbox_zero_point')
LANDMARK_SCALE = get_cfg('quantization', 'landmark_scale')
LANDMARK_ZERO_POINT = get_cfg('quantization', 'landmark_zero_point')

# Derived constants
HALF_WIDTH = WIDTH // 2
HALF_HEIGHT = HEIGHT // 2
MODEL_HM_WIDTH = MODEL_INPUT_WIDTH // MODEL_STRIDE   # 80 for 640x480 with stride 8
MODEL_HM_HEIGHT = MODEL_INPUT_HEIGHT // MODEL_STRIDE  # 60 for 640x480 with stride 8

# Tensor sizes (NHWC format) - for 640x480 input with stride 8 → 80x60 heatmap
HEATMAP_SIZE = 1 * MODEL_HM_HEIGHT * MODEL_HM_WIDTH * 1    # 4800
BBOX_SIZE = 1 * MODEL_HM_HEIGHT * MODEL_HM_WIDTH * 4       # 19200
LANDMARK_SIZE = 1 * MODEL_HM_HEIGHT * MODEL_HM_WIDTH * 10  # 48000
TOTAL_TENSOR_SIZE = HEATMAP_SIZE + BBOX_SIZE + LANDMARK_SIZE  # 72000

# Kalman Predictor Settings (from config or defaults)
KALMAN_MIN_MEASUREMENTS = get_cfg_default('kalman', 'min_measurements', 3)
KALMAN_MAX_UNCERTAINTY = get_cfg_default('kalman', 'max_uncertainty', 200)
KALMAN_SAFETY_MARGIN = get_cfg_default('kalman', 'safety_margin', 0.10)
KALMAN_FRAME_INTERVAL_MS = get_cfg_default('kalman', 'frame_interval_ms', 40)
KALMAN_VELOCITY_DAMPING = get_cfg_default('kalman', 'velocity_damping', 0.985)
KALMAN_MAX_FRAMES_WITHOUT_DETECTION = get_cfg_default('kalman', 'max_frames_without_detection', 10)

# Velocity-based dynamic margins (normalized by bbox size)
KALMAN_VELOCITY_MARGIN_GAIN = get_cfg_default('kalman', 'velocity_margin_gain', 1.5)
# Max velocity margin = base margin (so total max = 2× base)
KALMAN_MAX_VELOCITY_MARGIN = KALMAN_SAFETY_MARGIN

# Cold start detection (thresholds normalized by bbox size)
KALMAN_COLD_START_FRAMES = get_cfg_default('kalman', 'cold_start_frames', 15)
KALMAN_COLD_START_SPEED_THRESHOLD = get_cfg_default('kalman', 'cold_start_speed_threshold', 0.03)
KALMAN_COLD_START_INNOVATION_THRESHOLD = get_cfg_default('kalman', 'cold_start_innovation_threshold', 0.15)
KALMAN_COLD_START_MARGIN_BONUS = get_cfg_default('kalman', 'cold_start_margin_bonus', 0.10)
KALMAN_COLD_START_BOOST_FRAMES = get_cfg_default('kalman', 'cold_start_boost_frames', 5)

print(f"[KALMAN] Margins: base={KALMAN_SAFETY_MARGIN:.0%}, max={2*KALMAN_SAFETY_MARGIN:.0%} (horizontal full, vertical half)")

# Face Crop Pipeline Settings (from config or defaults)
FACE_CROP_MAX_SIZE = get_cfg_default('face_crop', 'max_size', 500)
FACE_CROP_BATCH_SIZE = get_cfg_default('face_crop', 'batch_size', 10)
FACE_CROP_OUTPUT_DIR = get_cfg_default('face_crop', 'output_dir', 'Faces')

# Multi-face tracking settings
MULTI_FACE_MAX_TRACKERS = get_cfg_default('multi_face', 'max_trackers', 5)
MULTI_FACE_GRACE_FRAMES = get_cfg_default('multi_face', 'grace_frames', 10)

# Face Quality Settings
FACE_QUALITY_ENABLED = get_cfg_default('face_quality', 'enabled', True)
FACE_QUALITY_MIN_SIZE = get_cfg_default('face_quality', 'min_face_size', 112)
FACE_QUALITY_SERIES_TIMEOUT = get_cfg_default('face_quality', 'series_timeout_sec', 5)

# Dynamic threshold settings
_dyn_thresh = _config.get('face_quality', {}).get('dynamic_threshold', {})
FACE_QUALITY_REF_EYE_DISTANCE = _dyn_thresh.get('reference_eye_distance', 35)
FACE_QUALITY_BASE_SHARPNESS_DAY = _dyn_thresh.get('base_sharpness_day', 50.0)
FACE_QUALITY_BASE_SHARPNESS_NIGHT = _dyn_thresh.get('base_sharpness_night', 25.0)
FACE_QUALITY_SCALING_BETA = _dyn_thresh.get('scaling_exponent_beta', 1.8)
FACE_QUALITY_FLOOR_FACTOR = _dyn_thresh.get('min_threshold_floor_factor', 0.3)

print(f"[QUALITY] Dynamic threshold: ref_eye={FACE_QUALITY_REF_EYE_DISTANCE}px, "
      f"base_day={FACE_QUALITY_BASE_SHARPNESS_DAY}, base_night={FACE_QUALITY_BASE_SHARPNESS_NIGHT}, "
      f"beta={FACE_QUALITY_SCALING_BETA}, floor={FACE_QUALITY_FLOOR_FACTOR}")

# Sun time classification settings (location-based day/night)
SUN_TIME_LATITUDE = get_cfg_default('sun_time', 'latitude', 52.23)  # Default: Warsaw, Poland
SUN_TIME_LONGITUDE = get_cfg_default('sun_time', 'longitude', 21.01)
SUN_TIME_TWILIGHT_MINUTES = get_cfg_default('sun_time', 'twilight_minutes', 30)  # Civil twilight margin
SUN_TIME_UTC_OFFSET = get_cfg_default('sun_time', 'utc_offset', None)  # None = auto-detect from system

# Output directory (absolute path)
if os.path.isabs(FACE_CROP_OUTPUT_DIR):
    FACES_OUTPUT_DIR = FACE_CROP_OUTPUT_DIR
else:
    FACES_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), FACE_CROP_OUTPUT_DIR)

# ============================================================================
# HRNet LANDMARKS CONFIGURATION (Step 5)
# ============================================================================

HRNET_ENABLED = get_cfg_default('hrnet', 'enabled', True)
HRNET_MODEL_PATH = get_cfg_default('hrnet', 'model_path', '/data/face_recognition/hrnet_face-hrnetface-w8a8.tflite')
HRNET_WRAPPER_PATH = get_cfg_default('hrnet', 'wrapper_path', '/data/face_recognition/hrnet_wrapper')
HRNET_INPUT_SIZE = get_cfg_default('hrnet', 'input_size', 256)
HRNET_HEATMAP_SIZE = get_cfg_default('hrnet', 'heatmap_size', 64)
HRNET_NUM_LANDMARKS = get_cfg_default('hrnet', 'num_landmarks', 29)
HRNET_OUTPUT_SCALE = get_cfg_default('hrnet', 'output_scale', 0.003781577106565237)
HRNET_OUTPUT_ZERO_POINT = get_cfg_default('hrnet', 'output_zero_point', 12)

# Build config dict for HRNetInference class (just communication params)
HRNET_INFERENCE_CONFIG = {
    'input_size': HRNET_INPUT_SIZE,
    'heatmap_size': HRNET_HEATMAP_SIZE,
    'num_landmarks': HRNET_NUM_LANDMARKS,
}

# Build full config for FaceLandmarkProcessor (includes landmark indices, kalman, ema)
LANDMARK_PROCESSOR_CONFIG = {
    'hrnet': _config.get('hrnet', {}),
    'landmark_processor': _config.get('landmark_processor', {}),
    'arcface': _config.get('arcface', {})
}

# ArcFace alignment settings
ARCFACE_OUTPUT_SIZE = get_cfg_default('arcface', 'output_size', 112)
_arcface_ref = get_cfg_default('arcface', 'reference_points', {})
ARCFACE_REF_LEFT_EYE = _arcface_ref.get('left_eye', [38.2946, 51.6963])
ARCFACE_REF_RIGHT_EYE = _arcface_ref.get('right_eye', [73.5318, 51.5014])
ARCFACE_REF_NOSE = _arcface_ref.get('nose', [56.0252, 71.7366])
ARCFACE_REF_MOUTH_LEFT = _arcface_ref.get('mouth_left', [41.5493, 92.3655])
ARCFACE_REF_MOUTH_RIGHT = _arcface_ref.get('mouth_right', [70.7299, 92.2041])

# ============================================================================
# ARCFACE BIOMETRIC CONFIGURATION
# ============================================================================

ARCFACE_BIOMETRIC_ENABLED = get_cfg_default('arcface_biometric', 'enabled', False)
ARCFACE_BIOMETRIC_MODEL_PATH = get_cfg_default('arcface_biometric', 'model_path', '/data/face_recognition/arcface_int8_quant.tflite')
ARCFACE_BIOMETRIC_WRAPPER_PATH = get_cfg_default('arcface_biometric', 'wrapper_path', '/data/face_recognition/arcface_wrapper')
ARCFACE_BIOMETRIC_INPUT_SIZE = get_cfg_default('arcface_biometric', 'input_size', 112)
ARCFACE_BIOMETRIC_EMBEDDING_DIM = get_cfg_default('arcface_biometric', 'embedding_dim', 512)

# Quantization parameters (mixed-precision model: int8 input, float32 output)
# Input: real = scale * (q - zero_point), where q is int8
# With scale=0.0078125 and zp=-1: maps pixel [0,255] -> normalized [-1,1]
ARCFACE_BIOMETRIC_INPUT_SCALE = get_cfg_default('arcface_biometric', 'input_scale', 0.0078125)
ARCFACE_BIOMETRIC_INPUT_ZP = get_cfg_default('arcface_biometric', 'input_zero_point', -1)
ARCFACE_BIOMETRIC_OUTPUT_SCALE = get_cfg_default('arcface_biometric', 'output_scale', 1.0)  # float32, no dequant
ARCFACE_BIOMETRIC_OUTPUT_ZP = get_cfg_default('arcface_biometric', 'output_zero_point', 0)

# Anchor database
ARCFACE_BIOMETRIC_ANCHORS_DIR = get_cfg_default('arcface_biometric', 'anchors_dir', 'Anchors')

# Matching thresholds
ARCFACE_BIOMETRIC_THRESHOLD_DAY = get_cfg_default('arcface_biometric', 'threshold_day', 0.45)
ARCFACE_BIOMETRIC_THRESHOLD_NIGHT = get_cfg_default('arcface_biometric', 'threshold_night', 0.40)
ARCFACE_BIOMETRIC_THRESHOLD_TWILIGHT = get_cfg_default('arcface_biometric', 'threshold_twilight', 0.42)

# Build config dict for ArcFaceInference class
ARCFACE_BIOMETRIC_CONFIG = {
    'input_size': ARCFACE_BIOMETRIC_INPUT_SIZE,
    'embedding_dim': ARCFACE_BIOMETRIC_EMBEDDING_DIM,
    'input_scale': ARCFACE_BIOMETRIC_INPUT_SCALE,
    'input_zero_point': ARCFACE_BIOMETRIC_INPUT_ZP,
    'output_scale': ARCFACE_BIOMETRIC_OUTPUT_SCALE,
    'output_zero_point': ARCFACE_BIOMETRIC_OUTPUT_ZP,
}

if ARCFACE_BIOMETRIC_ENABLED:
    print(f"[BIOMETRIC] ArcFace biometric recognition ENABLED")
    print(f"[BIOMETRIC] Model: {ARCFACE_BIOMETRIC_MODEL_PATH}")
    print(f"[BIOMETRIC] Anchors: {ARCFACE_BIOMETRIC_ANCHORS_DIR}")
    print(f"[BIOMETRIC] Thresholds: day={ARCFACE_BIOMETRIC_THRESHOLD_DAY}, night={ARCFACE_BIOMETRIC_THRESHOLD_NIGHT}, twilight={ARCFACE_BIOMETRIC_THRESHOLD_TWILIGHT}")
    print(f"[BIOMETRIC] Quantization: input_scale={ARCFACE_BIOMETRIC_INPUT_SCALE}, input_zp={ARCFACE_BIOMETRIC_INPUT_ZP}")

# ============================================================================
# BIOMETRIC POOL CONFIGURATION (New Adaptive Pattern System)
# ============================================================================

BIOMETRIC_POOL_ENABLED = get_cfg_default('biometric_pool', 'enabled', False)
BIOMETRIC_POOL_BASE_DIR = get_cfg_default('biometric_pool', 'base_dir', 'BiometricData')

if BIOMETRIC_POOL_ENABLED:
    print(f"[BIOMETRIC_POOL] Pool system ENABLED")
    print(f"[BIOMETRIC_POOL] Base directory: {BIOMETRIC_POOL_BASE_DIR}")
    _pool_cfg = _config.get('biometric_pool', {})
    print(f"[BIOMETRIC_POOL] Thresholds: day={_pool_cfg.get('threshold_day', 0.50)}, "
          f"night={_pool_cfg.get('threshold_night', 0.45)}, twilight={_pool_cfg.get('threshold_twilight', 0.47)}")

# ============================================================================
# DOOR ACCESS CONTROLLER CONFIGURATION
# ============================================================================

DOOR_ACCESS_ENABLED = get_cfg_default('door_access', 'enabled', False)
DOOR_ACCESS_CAMERA_IP = get_cfg_default('door_access', 'camera_ip', '192.168.1.64')
DOOR_ACCESS_USERNAME = get_cfg_default('door_access', 'username', 'admin')
DOOR_ACCESS_PASSWORD = get_cfg_default('door_access', 'password', '')
DOOR_ACCESS_LOG_FILE = get_cfg_default('door_access', 'log_file', 'logs/access_log.txt')

# Backlight timing
_door_backlight_cfg = _config.get('door_access', {}).get('backlight', {})
DOOR_ACCESS_BACKLIGHT_MIN_ON = _door_backlight_cfg.get('min_on_time', 2.0)
DOOR_ACCESS_BACKLIGHT_MIN_OFF = _door_backlight_cfg.get('min_off_time', 1.0)
DOOR_ACCESS_BACKLIGHT_MIN_INTERVAL = _door_backlight_cfg.get('min_request_interval', 1.0)

# Door signal timing
_door_signal_cfg = _config.get('door_access', {}).get('door', {})
DOOR_ACCESS_COOLDOWN = _door_signal_cfg.get('cooldown_after_all_lost', 5.0)

# ============================================================================
# SWITCHBOT LOCK ULTRA CONFIGURATION
# ============================================================================
SWITCHBOT_LOCK_ENABLED = get_cfg_default('switchbot_lock', 'enabled', False)
if SWITCHBOT_LOCK_ENABLED:
    SWITCHBOT_LOCK_CONFIG = _config.get('switchbot_lock', {})
    print(f"[SWITCHBOT] Lock Controller ENABLED (daemon architecture)")
    print(f"[SWITCHBOT]   Auto-lock timeout: {SWITCHBOT_LOCK_CONFIG.get('auto_lock_timeout_sec', 300)}s")
    print(f"[SWITCHBOT]   Exit mode timeout: {SWITCHBOT_LOCK_CONFIG.get('exit_mode_timeout_sec', 30)}s")
    print(f"[SWITCHBOT]   BLE poll interval: {SWITCHBOT_LOCK_CONFIG.get('ble_poll_interval_sec', 3.0)}s")
else:
    SWITCHBOT_LOCK_CONFIG = {}

if DOOR_ACCESS_ENABLED:
    print(f"[DOOR_ACCESS] Controller ENABLED")
    print(f"[DOOR_ACCESS] Camera: {DOOR_ACCESS_CAMERA_IP}")
    print(f"[DOOR_ACCESS] Backlight timing: on={DOOR_ACCESS_BACKLIGHT_MIN_ON}s, off={DOOR_ACCESS_BACKLIGHT_MIN_OFF}s, interval={DOOR_ACCESS_BACKLIGHT_MIN_INTERVAL}s")
    print(f"[DOOR_ACCESS] Door cooldown: {DOOR_ACCESS_COOLDOWN}s")

# ============================================================================
# DISPLAY DETECTION CONFIGURATION (Headless Mode Support)
# ============================================================================
DISPLAY_CHECK_INTERVAL = get_cfg_default('display', 'check_interval', 5)  # Seconds between HDMI checks
DISPLAY_RESTART_ON_CHANGE = get_cfg_default('display', 'restart_on_change', True)  # Auto-restart on HDMI change

# ============================================================================
# CALIBRATION CAPTURE CONFIGURATION
# ============================================================================

def preprocess_for_hrnet(image):
    """
    Preprocess image for HRNet inference: padding to square + resize to 256x256.
    
    This ensures no distortion of face geometry. The image is padded with black
    bars (letterbox/pillarbox) to make it square before resizing.
    
    Args:
        image: RGB numpy array of any size (typically rectangular face crop)
        
    Returns:
        tuple: (img_256, pad_info)
            - img_256: RGB numpy array 256x256 ready for HRNet
            - pad_info: dict with padding details for coordinate mapping:
                - 'original_h': original height
                - 'original_w': original width  
                - 'padded_size': size of intermediate square
                - 'pad_x': x offset of original in padded square
                - 'pad_y': y offset of original in padded square
    """
    h, w = image.shape[:2]
    padded_size = max(h, w)
    
    # Calculate padding offsets (center the image)
    pad_x = (padded_size - w) // 2
    pad_y = (padded_size - h) // 2
    
    # Pad to square with black bars
    if h != w:
        padded = np.zeros((padded_size, padded_size, 3), dtype=np.uint8)
        padded[pad_y:pad_y+h, pad_x:pad_x+w] = image
    else:
        padded = image
    
    # Resize to 256x256 (no distortion since it's already square)
    img_256 = cv2.resize(padded, (HRNET_INPUT_SIZE, HRNET_INPUT_SIZE), 
                         interpolation=cv2.INTER_LINEAR)
    
    pad_info = {
        'original_h': h,
        'original_w': w,
        'padded_size': padded_size,
        'pad_x': pad_x,
        'pad_y': pad_y
    }
    
    return img_256, pad_info


def extract_face_roi(crop_rgb, landmarks_5):
    """
    Extract face ROI from crop based on landmarks for sharpness analysis.
    
    ROI covers eyes and nose region (excludes mouth - it moves during speech).
    Uses half inter-eye distance as margin on all sides except bottom.
    Bottom is set halfway between nose tip and mouth.
    
    Args:
        crop_rgb: RGB numpy array (original face crop)
        landmarks_5: np.array[5, 2] - landmarks in crop coordinates
                     [left_eye, right_eye, nose_tip, mouth_left, mouth_right]
    
    Returns:
        tuple: (roi_gray, roi_info) or (None, None) if extraction fails
            - roi_gray: Grayscale ROI for Laplacian analysis
            - roi_info: dict with ROI details:
                - 'width': ROI width in pixels
                - 'height': ROI height in pixels
                - 'eye_distance': inter-eye distance (used for threshold scaling)
                - 'x1', 'y1', 'x2', 'y2': ROI coordinates
    """
    if landmarks_5 is None or len(landmarks_5) != 5:
        return None, None
    
    crop_h, crop_w = crop_rgb.shape[:2]
    
    # Extract landmark positions
    left_eye = landmarks_5[0]
    right_eye = landmarks_5[1]
    nose_tip = landmarks_5[2]
    mouth_left = landmarks_5[3]
    mouth_right = landmarks_5[4]
    
    # Calculate inter-eye distance (primary measure of face size)
    eye_distance = np.linalg.norm(right_eye - left_eye)
    
    # Sanity check
    if eye_distance < 5:
        return None, None
    
    half_eye_dist = eye_distance / 2
    
    # ROI boundaries:
    # TOP: half eye distance above the higher eye
    # LEFT: half eye distance left of the leftmost eye
    # RIGHT: half eye distance right of the rightmost eye
    # BOTTOM: halfway between nose tip and mouth center
    
    top = min(left_eye[1], right_eye[1]) - half_eye_dist
    left = min(left_eye[0], right_eye[0]) - half_eye_dist
    right = max(left_eye[0], right_eye[0]) + half_eye_dist
    
    mouth_center_y = (mouth_left[1] + mouth_right[1]) / 2
    bottom = (nose_tip[1] + mouth_center_y) / 2
    
    # Sanity check: bottom must be below top
    if bottom <= top:
        return None, None
    
    # ROI coordinates (clamped to crop boundaries)
    x1 = int(max(0, left))
    y1 = int(max(0, top))
    x2 = int(min(crop_w, right))
    y2 = int(min(crop_h, bottom))
    
    # Check valid ROI
    actual_width = x2 - x1
    actual_height = y2 - y1
    if actual_width < 10 or actual_height < 10:
        return None, None
    
    # Extract ROI and convert to grayscale
    roi_rgb = crop_rgb[y1:y2, x1:x2]
    roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    
    roi_info = {
        'width': actual_width,
        'height': actual_height,
        'eye_distance': eye_distance,
        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
    }
    
    return roi_gray, roi_info


def calculate_dynamic_threshold(eye_distance, is_day, base_day=None, base_night=None):
    """
    Calculate dynamic sharpness threshold based on face size.
    
    Larger face (closer to camera) requires lower threshold because the same
    visual sharpness produces lower Laplacian variance when spread over more pixels.
    
    Uses inter-eye distance as the primary measure of face size - it's stable,
    well-defined, and independent of ROI shape.
    
    Formula:
        T_dyn = T_base * (eye_ref / eye_distance)^beta
        T_final = max(T_dyn, T_base * floor_factor)
    
    Args:
        eye_distance: Inter-eye distance in pixels (from landmarks)
        is_day: True for day threshold, False for night
        base_day: Optional custom base threshold for day (default: from config)
        base_night: Optional custom base threshold for night (default: from config)
    
    Returns:
        tuple: (threshold, debug_info)
            - threshold: Final threshold value
            - debug_info: dict with calculation details
    """
    # Select base threshold (use custom if provided, otherwise from config)
    if is_day:
        t_base = base_day if base_day is not None else FACE_QUALITY_BASE_SHARPNESS_DAY
    else:
        t_base = base_night if base_night is not None else FACE_QUALITY_BASE_SHARPNESS_NIGHT
    
    # Reference inter-eye distance (ArcFace 112x112 standard: ~35px)
    eye_ref = FACE_QUALITY_REF_EYE_DISTANCE
    
    # Scaling exponent
    beta = FACE_QUALITY_SCALING_BETA
    
    # Floor factor
    floor_factor = FACE_QUALITY_FLOOR_FACTOR
    
    # Calculate dynamic threshold
    if eye_distance > 0:
        t_dyn = t_base * (eye_ref / eye_distance) ** beta
    else:
        t_dyn = t_base
    
    # Apply floor (minimum threshold)
    t_floor = t_base * floor_factor
    t_final = max(t_dyn, t_floor)
    
    debug_info = {
        't_base': t_base,
        't_dyn': t_dyn,
        't_floor': t_floor,
        't_final': t_final,
        'eye_distance': eye_distance,
        'scaling_ratio': eye_ref / eye_distance if eye_distance > 0 else 0
    }
    
    return t_final, debug_info


def check_roi_sharpness(crop_rgb, landmarks_5, is_day):
    """
    Check sharpness on face ROI with dynamic threshold.
    
    Args:
        crop_rgb: RGB numpy array (original face crop)
        landmarks_5: np.array[5, 2] - landmarks in crop coordinates
        is_day: True for day threshold, False for night
    
    Returns:
        tuple: (is_sharp, sharpness, threshold, roi_info) or (False, 0, 0, None) on error
    """
    # Extract ROI
    roi_gray, roi_info = extract_face_roi(crop_rgb, landmarks_5)
    if roi_gray is None:
        return False, 0, 0, None
    
    # Calculate sharpness (Laplacian variance)
    laplacian = cv2.Laplacian(roi_gray, cv2.CV_64F)
    sharpness = laplacian.var()
    
    # Calculate dynamic threshold based on inter-eye distance
    threshold, _ = calculate_dynamic_threshold(roi_info['eye_distance'], is_day)
    
    # Decision
    is_sharp = sharpness >= threshold
    
    return is_sharp, sharpness, threshold, roi_info


# Calibration quality thresholds from biometric_pool config
_pool_quality_cfg = _config.get('biometric_pool', {})
_pool_day_cfg = _pool_quality_cfg.get('day', {})
_pool_night_cfg = _pool_quality_cfg.get('night', {})
POOL_CALIB_DAY_LAPLACIAN = _pool_day_cfg.get('laplacian_threshold', 120)
POOL_CALIB_NIGHT_LAPLACIAN = _pool_night_cfg.get('laplacian_threshold', 90)

def check_calibration_quality(sharpness, eye_distance, is_day):
    """
    Check if sharpness meets HIGHER thresholds for calibration capture.
    
    Calibration requires higher quality images than normal pipeline.
    Uses the same dynamic threshold formula but with higher base values
    from biometric_pool config section.
    
    Args:
        sharpness: Already calculated sharpness value (Laplacian variance)
        eye_distance: Inter-eye distance in pixels (from roi_info)
        is_day: True for day threshold, False for night
    
    Returns:
        tuple: (is_calibration_quality, calib_threshold)
    """
    calib_threshold, _ = calculate_dynamic_threshold(
        eye_distance, 
        is_day,
        base_day=POOL_CALIB_DAY_LAPLACIAN,     # From biometric_pool.day.laplacian_threshold
        base_night=POOL_CALIB_NIGHT_LAPLACIAN  # From biometric_pool.night.laplacian_threshold
    )
    
    is_calibration_quality = sharpness >= calib_threshold
    return is_calibration_quality, calib_threshold

print(f"[HRNET] Enabled: {HRNET_ENABLED}")
if HRNET_ENABLED:
    print(f"[HRNET] Model: {HRNET_MODEL_PATH}")
    print(f"[HRNET] Wrapper: {HRNET_WRAPPER_PATH}")
    _lm_indices = _config.get('hrnet', {}).get('landmark_indices', {})
    print(f"[HRNET] Eye corners: L={_lm_indices.get('left_eye_left_corner', 8)},{_lm_indices.get('left_eye_right_corner', 10)},{_lm_indices.get('left_eye_top', 12)},{_lm_indices.get('left_eye_bottom', 13)}")
    print(f"[HRNET] Eye corners: R={_lm_indices.get('right_eye_left_corner', 11)},{_lm_indices.get('right_eye_right_corner', 9)},{_lm_indices.get('right_eye_top', 14)},{_lm_indices.get('right_eye_bottom', 15)}")
    print(f"[HRNET] Nose tip: {_lm_indices.get('nose_tip', 20)}")
    print(f"[HRNET] Mouth corners: L={_lm_indices.get('mouth_left', 22)}, R={_lm_indices.get('mouth_right', 23)}")
    _proc_cfg = _config.get('landmark_processor', {})
    print(f"[HRNET] smooth_scores EMA: alpha={_proc_cfg.get('smooth_scores_effective_alpha', 0.4)} (time-aware)")
    _pose_cfg = _config.get('landmark_processor', {}).get('pose_gate', {})
    print(f"[HRNET] pose EMA: alpha={_pose_cfg.get('ema_alpha', 0.4)} (time-aware), Quality threshold: {_proc_cfg.get('quality_threshold', 0.25)}")


# ============================================================================
# SUN TIME CLASSIFICATION SYSTEM
# ============================================================================

class SunTimeClassifier:
    """
    Classifies time as DAY, NIGHT, or TWILIGHT based on sun position.
    
    Uses astronomical calculations for sunrise/sunset times with:
    - Equation of Time correction (±16 min due to elliptical orbit)
    - Timezone offset correction (local clock vs solar time)
    
    Classification:
        'DAY' - Sun is above horizon (+ twilight margin after sunrise)
        'NIGHT' - Sun is below horizon (+ twilight margin after sunset)
        'TWILIGHT' - Within twilight_minutes of sunrise or sunset
    """
    
    def __init__(self, latitude: float, longitude: float, twilight_minutes: int = 30, utc_offset: float = None):
        """
        Args:
            latitude: Location latitude in degrees (positive = North)
            longitude: Location longitude in degrees (positive = East)
            twilight_minutes: Minutes before/after sunrise/sunset for twilight
            utc_offset: Hours offset from UTC (e.g., 1 for CET, 2 for CEST)
                       If None, will be auto-detected from system
        """
        self.latitude = latitude
        self.longitude = longitude
        self.twilight_minutes = twilight_minutes
        
        # Auto-detect UTC offset from system if not provided
        if utc_offset is None:
            # Get local timezone offset in hours
            import time
            # Use tm_isdst to check if DST is currently active, not just available
            # time.daylight only indicates if the timezone HAS DST, not if it's active now
            if time.localtime().tm_isdst and time.daylight:
                self.utc_offset = -time.altzone / 3600
            else:
                self.utc_offset = -time.timezone / 3600
        else:
            self.utc_offset = utc_offset
        
        # Cache for today's sun times
        self._cache_date = None
        self._sunrise = None
        self._sunset = None
        
        # Statistics
        self.stats = {
            'total': 0,
            'day': 0,
            'night': 0,
            'twilight': 0
        }
        
        print(f"[SUN-TIME] Initialized: lat={latitude:.2f}, lon={longitude:.2f}, "
              f"UTC{self.utc_offset:+.0f}, twilight={twilight_minutes}min")
    
    def _calculate_sun_times(self, date):
        """
        Calculate sunrise and sunset times for a given date.
        
        Uses NOAA Solar Calculator algorithm with:
        - Accurate solar declination
        - Equation of Time
        - Atmospheric refraction (~0.833°)
        - Timezone offset
        
        Returns:
            tuple: (sunrise_hour, sunset_hour) in LOCAL CLOCK TIME
        """
        day_of_year = date.timetuple().tm_yday
        lat_rad = math.radians(self.latitude)
        
        # Fractional year (gamma) in radians
        # For non-leap year approximation
        gamma = 2 * math.pi / 365 * (day_of_year - 1)
        
        # Solar declination (NOAA formula, more accurate)
        decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
                - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
                - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
        
        # Equation of Time (NOAA formula, in minutes)
        eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                          - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
        
        # Hour angle at sunrise/sunset (with refraction correction)
        # -0.833° accounts for atmospheric refraction and sun's apparent radius
        zenith = math.radians(90.833)  # 90° + 0.833°
        
        cos_hour_angle = (math.cos(zenith) - math.sin(lat_rad) * math.sin(decl)) / \
                        (math.cos(lat_rad) * math.cos(decl))
        
        # Handle polar day/night
        if cos_hour_angle < -1:
            return 0.0, 24.0  # Polar day
        elif cos_hour_angle > 1:
            return 12.0, 12.0  # Polar night
        
        # Hour angle in degrees
        hour_angle = math.degrees(math.acos(cos_hour_angle))
        
        # Sunrise and sunset in UTC minutes from midnight
        sunrise_utc = 720 - 4 * (self.longitude + hour_angle) - eqtime
        sunset_utc = 720 - 4 * (self.longitude - hour_angle) - eqtime
        
        # Convert to local clock time (hours)
        sunrise = (sunrise_utc / 60.0 + self.utc_offset) % 24.0
        sunset = (sunset_utc / 60.0 + self.utc_offset) % 24.0
        
        return sunrise, sunset
    
    def _update_cache(self, now):
        """Update cached sun times if date changed."""
        today = now.date()
        
        if self._cache_date != today:
            self._sunrise, self._sunset = self._calculate_sun_times(today)
            self._cache_date = today
            
            # Format for logging
            sr_h = int(self._sunrise)
            sr_m = int((self._sunrise - sr_h) * 60)
            ss_h = int(self._sunset)
            ss_m = int((self._sunset - ss_h) * 60)
            print(f"[SUN-TIME] {today}: sunrise={sr_h:02d}:{sr_m:02d}, sunset={ss_h:02d}:{ss_m:02d}")
    
    def classify(self, timestamp=None):
        """
        Classify current time as DAY, NIGHT, or TWILIGHT.
        
        Args:
            timestamp: Optional datetime, uses current time if None
            
        Returns:
            dict: {
                'classification': 'DAY'|'NIGHT'|'TWILIGHT',
                'current_hour': float,
                'sunrise': float,
                'sunset': float,
                'minutes_to_sunrise': float (if relevant),
                'minutes_to_sunset': float (if relevant)
            }
        """
        self.stats['total'] += 1
        
        if timestamp is None:
            now = datetime.now()
        else:
            now = timestamp
        
        # Update cache if needed
        self._update_cache(now)
        
        # Current time as decimal hours
        current_hour = now.hour + now.minute / 60.0 + now.second / 3600.0
        
        # Twilight threshold in hours
        twilight_hours = self.twilight_minutes / 60.0
        
        # Calculate minutes to sunrise/sunset
        minutes_to_sunrise = (self._sunrise - current_hour) * 60
        minutes_to_sunset = (self._sunset - current_hour) * 60
        
        result = {
            'current_hour': round(current_hour, 2),
            'sunrise': round(self._sunrise, 2),
            'sunset': round(self._sunset, 2),
            'minutes_to_sunrise': round(minutes_to_sunrise, 1),
            'minutes_to_sunset': round(minutes_to_sunset, 1)
        }
        
        # Check twilight zones first
        # Morning twilight: sunrise - twilight to sunrise + twilight
        if abs(current_hour - self._sunrise) * 60 <= self.twilight_minutes:
            self.stats['twilight'] += 1
            result['classification'] = 'TWILIGHT'
            result['twilight_type'] = 'dawn'
            return result
        
        # Evening twilight: sunset - twilight to sunset + twilight
        if abs(current_hour - self._sunset) * 60 <= self.twilight_minutes:
            self.stats['twilight'] += 1
            result['classification'] = 'TWILIGHT'
            result['twilight_type'] = 'dusk'
            return result
        
        # Day: after sunrise+twilight and before sunset-twilight
        if current_hour > self._sunrise + twilight_hours and current_hour < self._sunset - twilight_hours:
            self.stats['day'] += 1
            result['classification'] = 'DAY'
            return result
        
        # Night: before sunrise-twilight or after sunset+twilight
        self.stats['night'] += 1
        result['classification'] = 'NIGHT'
        return result
    
    def get_classification_folder(self, timestamp=None):
        """
        Get folder name for classification.
        
        Returns:
            str: 'day', 'night', or 'twilight'
        """
        result = self.classify(timestamp)
        return result['classification'].lower()
    
    def is_ready(self):
        """Always ready (no external dependencies)."""
        return True
    
    def get_stats(self):
        """Get classification statistics."""
        return self.stats.copy()

# ============================================================================
# CROP AND PILLARBOX CALCULATIONS
# ============================================================================

def calculate_crop_params(src_w, src_h, target_ratio, alignment='center'):
    """Calculate UV parameters for cropping source to target aspect ratio."""
    src_ratio = src_w / src_h
    
    if src_ratio <= target_ratio:
        return 0.0, 1.0
    
    target_width = src_h * target_ratio
    crop_width_uv = target_width / src_w
    total_crop_uv = 1.0 - crop_width_uv
    
    if alignment == 'left':
        crop_left_uv = 0.0
    elif alignment == 'right':
        crop_left_uv = total_crop_uv
    else:  # 'center'
        crop_left_uv = total_crop_uv / 2.0
    
    return crop_left_uv, crop_width_uv


def calculate_pillarbox_params(display_ratio, content_ratio, alignment='center'):
    """Calculate pillarbox parameters for displaying content in wider display."""
    if content_ratio >= display_ratio:
        return 0.0, 0.0, 1.0
    
    content_width = content_ratio / display_ratio
    total_pillar = 1.0 - content_width
    
    if alignment == 'left':
        pillar_left = 0.0
        pillar_right = total_pillar
    elif alignment == 'right':
        pillar_left = total_pillar
        pillar_right = 0.0
    else:  # 'center'
        pillar_left = total_pillar / 2.0
        pillar_right = total_pillar / 2.0
    
    return pillar_left, pillar_right, content_width


def calculate_hw_crop_params(src_w, src_h, target_ratio, alignment='center'):
    """Calculate pixel-based crop parameters for hardware transform."""
    src_ratio = src_w / src_h
    
    if src_ratio <= target_ratio:
        return 0, 0, src_w, src_h
    
    crop_h = src_h
    crop_w = int(src_h * target_ratio)
    crop_y = 0
    total_crop = src_w - crop_w
    
    if alignment == 'left':
        crop_x = 0
    elif alignment == 'right':
        crop_x = total_crop
    else:  # 'center'
        crop_x = total_crop // 2
    
    return crop_x, crop_y, crop_w, crop_h


# Calculate crop parameters at startup
CROP_LEFT_UV, CROP_WIDTH_UV = calculate_crop_params(
    WIDTH, HEIGHT, 
    MODEL_INPUT_WIDTH / MODEL_INPUT_HEIGHT,
    CROP_ALIGNMENT
)

PILLAR_LEFT, PILLAR_RIGHT, PILLAR_WIDTH = calculate_pillarbox_params(
    WIDTH / HEIGHT,
    MODEL_INPUT_WIDTH / MODEL_INPUT_HEIGHT,
    CROP_ALIGNMENT
)

HW_CROP_X, HW_CROP_Y, HW_CROP_W, HW_CROP_H = calculate_hw_crop_params(
    WIDTH, HEIGHT,
    MODEL_INPUT_WIDTH / MODEL_INPUT_HEIGHT,
    CROP_ALIGNMENT
)

print(f"[CROP] Alignment: {CROP_ALIGNMENT}")
print(f"[CROP] Display UV: left={CROP_LEFT_UV:.4f}, width={CROP_WIDTH_UV:.4f}")
print(f"[CROP] ML pixels: x={HW_CROP_X}, y={HW_CROP_Y}, w={HW_CROP_W}, h={HW_CROP_H}")
print(f"[PILLARBOX] left={PILLAR_LEFT:.4f}, right={PILLAR_RIGHT:.4f}, content={PILLAR_WIDTH:.4f}")

# ============================================================================
# FACE DETECTION POSTPROCESSING
# ============================================================================

def sigmoid(x):
    """Sigmoid activation function with numerical stability."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def max_pool2d_np(x, kernel_size=3):
    """Optimized max pooling 2D with same padding."""
    h, w = x.shape
    pad = kernel_size // 2
    x_padded = np.pad(x, ((pad, pad), (pad, pad)), mode='edge')
    
    result = x_padded[pad:pad+h, pad:pad+w].copy()
    for i in range(kernel_size):
        for j in range(kernel_size):
            if i == pad and j == pad:
                continue
            result = np.maximum(result, x_padded[i:i+h, j:j+w])
    return result


def nms_boxes(boxes, iou_threshold=0.3):
    """Non-maximum suppression for bounding boxes."""
    if len(boxes) == 0:
        return []
    
    boxes = sorted(boxes, key=lambda b: b['score'], reverse=True)
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes if compute_iou(best, b) < iou_threshold]
    
    return keep


def compute_iou(box1, box2):
    """Compute IoU between two boxes."""
    x1 = max(box1['x'], box2['x'])
    y1 = max(box1['y'], box2['y'])
    x2 = min(box1['x'] + box1['w'], box2['x'] + box2['w'])
    y2 = min(box1['y'] + box1['h'], box2['y'] + box2['h'])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = box1['w'] * box1['h']
    area2 = box2['w'] * box2['h']
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def parse_tensors_nhwc(data, is_quantized=False):
    """Parse TFLite output tensors in NHWC format with dequantization."""
    heatmap_raw = data[0:HEATMAP_SIZE].reshape(MODEL_HM_HEIGHT, MODEL_HM_WIDTH, 1)[:, :, 0].astype(np.float32)
    if is_quantized:
        heatmap = HEATMAP_SCALE * (heatmap_raw - HEATMAP_ZERO_POINT)
    else:
        heatmap = heatmap_raw
    
    bbox_start = HEATMAP_SIZE
    bbox_raw = data[bbox_start:bbox_start + BBOX_SIZE].reshape(MODEL_HM_HEIGHT, MODEL_HM_WIDTH, 4).astype(np.float32)
    if is_quantized:
        bbox_raw = BBOX_SCALE * (bbox_raw - BBOX_ZERO_POINT)
    bbox = bbox_raw.transpose(2, 0, 1)
    
    landmark_start = HEATMAP_SIZE + BBOX_SIZE
    landmark_raw = data[landmark_start:landmark_start + LANDMARK_SIZE].reshape(MODEL_HM_HEIGHT, MODEL_HM_WIDTH, 10).astype(np.float32)
    if is_quantized:
        landmark_raw = LANDMARK_SCALE * (landmark_raw - LANDMARK_ZERO_POINT)
    landmark = landmark_raw.transpose(2, 0, 1)
    
    return heatmap, bbox, landmark


def detect_faces(heatmap, bbox, landmark, threshold=DETECTION_THRESHOLD, 
                 nms_iou=NMS_IOU_THRESHOLD, stride=MODEL_STRIDE):
    """Detect faces from model output tensors."""
    hm = sigmoid(heatmap)
    hm_pool = max_pool2d_np(hm, 3)
    
    peaks = (hm == hm_pool) & (hm > threshold)
    ys, xs = np.where(peaks)
    scores = hm[peaks]
    
    order = np.argsort(-scores)
    
    faces = []
    for idx in order[:100]:
        cx, cy = xs[idx], ys[idx]
        score = scores[idx]
        
        x_off, y_off, r_off, b_off = bbox[:, cy, cx]
        
        x = int((cx - x_off) * stride)
        y = int((cy - y_off) * stride)
        r = int((cx + r_off) * stride)
        b = int((cy + b_off) * stride)
        
        x = max(0, min(x, MODEL_INPUT_WIDTH - 1))
        y = max(0, min(y, MODEL_INPUT_HEIGHT - 1))
        r = max(0, min(r, MODEL_INPUT_WIDTH - 1))
        b = max(0, min(b, MODEL_INPUT_HEIGHT - 1))
        
        w_box = r - x
        h_box = b - y
        
        if w_box > 10 and h_box > 10:
            faces.append({
                'x': x, 'y': y, 'w': w_box, 'h': h_box,
                'score': float(score),
                'cx': cx, 'cy': cy
            })
    
    if nms_iou > 0:
        faces = nms_boxes(faces, nms_iou)
    
    return faces


def map_to_camera_coords(x_model, y_model, w_model, h_model):
    """Map coordinates from model space (640x480) to camera space (1920x1080)."""
    scale = HW_CROP_W / MODEL_INPUT_WIDTH
    
    x_crop = x_model * scale
    y_crop = y_model * scale
    w_crop = w_model * scale
    h_crop = h_model * scale
    
    x_camera = x_crop + HW_CROP_X
    y_camera = y_crop + HW_CROP_Y
    
    return int(x_camera), int(y_camera), int(w_crop), int(h_crop)


# ============================================================================
# GLSL SHADERS
# ============================================================================

def make_passthrough_shader():
    """Simple passthrough shader - no modifications, but with bbox support."""
    return '''#version 100
#ifdef GL_ES
precision highp float;
#endif
varying vec2 v_texcoord;
uniform sampler2D tex;

// Bbox uniforms (normalized 0-1 coordinates)
uniform float bbox_x;
uniform float bbox_y;
uniform float bbox_w;
uniform float bbox_h;
uniform float bbox_visible;

void main() {
    vec2 uv = v_texcoord;
    vec4 color = texture2D(tex, uv);
    
    // Draw bbox if visible
    if (bbox_visible > 0.5 && bbox_w > 0.01 && bbox_h > 0.01) {
        float border = 0.004;
        bool in_bbox = uv.x >= bbox_x && uv.x <= bbox_x + bbox_w &&
                       uv.y >= bbox_y && uv.y <= bbox_y + bbox_h;
        if (in_bbox) {
            bool on_border = uv.x <= bbox_x + border || 
                             uv.x >= bbox_x + bbox_w - border ||
                             uv.y <= bbox_y + border || 
                             uv.y >= bbox_y + bbox_h - border;
            if (on_border) {
                color = vec4(0.0, 1.0, 0.0, 1.0);  // Green border
            }
        }
    }
    
    gl_FragColor = color;
}'''


def make_distortion_shader(k1=K1, k2=K2, k3=K3, k4=K4,
                           cx=CENTER_X, cy=CENTER_Y, 
                           fov_degrees=FOV_DEGREES,
                           scale=1.0,
                           crop_left_uv=0.0, crop_width_uv=1.0,
                           pillar_left=0.0, pillar_right=0.0, pillar_content_width=1.0):
    """Generate GLSL shader with Kannala-Brandt fisheye + stereographic projection.
    
    This shader uses angle-based distortion (θ) instead of radius-based (r),
    which is stable for wide FOV (>120°) cameras.
    """
    bt601_enabled = 1 if BT601_TO_FULL else 0
    has_pillarbox = 1 if (pillar_left > 0.001 or pillar_right > 0.001) else 0
    
    import math
    w = float(WIDTH)
    h = float(HEIGHT)
    half_w = w * 0.5
    half_h = h * 0.5
    half_diag = math.sqrt(half_w * half_w + half_h * half_h)
    
    fov_rad = fov_degrees * math.pi / 180.0
    half_fov = fov_rad * 0.5
    
    # Focal lengths for projections
    f_equidistant = half_diag / half_fov
    f_stereo = half_diag / (2.0 * math.tan(half_fov * 0.5))
    
    # Center in pixels
    cx_px = cx * w
    cy_px = cy * h
    
    return f'''#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 v_texcoord;
uniform sampler2D tex;

// Bbox uniforms (normalized 0-1 coordinates, in CROPPED space)
uniform float bbox_x;
uniform float bbox_y;
uniform float bbox_w;
uniform float bbox_h;
uniform float bbox_visible;

const float PI = 3.14159265359;

// Image dimensions
const float img_width = {w};
const float img_height = {h};

// Projection parameters
const float half_diag = {half_diag};
const float half_fov = {half_fov};
const float f_equidistant = {f_equidistant};
const float f_stereo = {f_stereo};

// Center in pixels
const float cx_px = {cx_px};
const float cy_px = {cy_px};

// Kannala-Brandt coefficients (angle-based distortion)
const float k1 = {k1};
const float k2 = {k2};
const float k3 = {k3};
const float k4 = {k4};

const float scale = {scale};

const float crop_left = {crop_left_uv};
const float crop_width = {crop_width_uv};

const float pillar_left = {pillar_left};
const float pillar_right = {pillar_right};
const float content_width = {pillar_content_width};
const int has_pillarbox = {has_pillarbox};

const float saturation = {SATURATION};
const float exposure = {EXPOSURE};
const float brightness = {BRIGHTNESS};
const float contrast = {CONTRAST};
const float gamma_val = {GAMMA};
const int bt601Enabled = {bt601_enabled};

vec3 adjustColors(vec3 color) {{
    if (bt601Enabled == 1) {{
        color = (color - 0.0627) * 1.164;
    }}
    color = color * exposure;
    if (contrast != 1.0) {{
        color = (color - 0.18) * contrast + 0.18;
    }}
    color = color * brightness;
    if (gamma_val != 1.0) {{
        color = pow(max(color, vec3(0.0)), vec3(1.0 / gamma_val));
    }}
    float gray = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(vec3(gray), color, saturation);
    return clamp(color, 0.0, 1.0);
}}

void main() {{
    vec2 uv = v_texcoord;
    vec2 uv_for_bbox = uv;
    
    // Pillarbox handling
    if (has_pillarbox == 1) {{
        if (uv.x < pillar_left || uv.x > (1.0 - pillar_right)) {{
            gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }}
        uv_for_bbox.x = (uv.x - pillar_left) / content_width;
        uv.x = (uv.x - pillar_left) / content_width;
    }}
    
    // Apply crop and scale
    uv.x = uv.x * crop_width + crop_left;
    uv = (uv - 0.5) / scale + 0.5;
    
    // Convert UV to pixels
    float px_x = uv.x * img_width;
    float px_y = uv.y * img_height;
    
    // Position relative to projection center
    float pos_x = px_x - cx_px;
    float pos_y = px_y - cy_px;
    
    // Output radius in stereographic space
    float r_out = sqrt(pos_x * pos_x + pos_y * pos_y);
    
    // Center pixel - no transformation
    if (r_out < 0.5) {{
        vec4 color = texture2D(tex, v_texcoord);
        color.rgb = adjustColors(color.rgb);
        gl_FragColor = color;
        return;
    }}
    
    // STEP 1: Inverse stereographic projection -> angle θ
    float theta = 2.0 * atan(r_out / (2.0 * f_stereo));
    
    // STEP 2: Kannala-Brandt distortion (angle-based, does NOT diverge!)
    float theta2 = theta * theta;
    float theta4 = theta2 * theta2;
    float theta6 = theta4 * theta2;
    float theta8 = theta4 * theta4;
    float theta_d = theta * (1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8);
    
    // STEP 3: Equidistant mapping to source radius
    float r_src = f_equidistant * theta_d;
    
    // STEP 4: Calculate source coordinates
    float ratio = r_src / r_out;
    float src_x = pos_x * ratio + cx_px;
    float src_y = pos_y * ratio + cy_px;
    
    // Convert to UV
    vec2 src_uv = vec2(src_x / img_width, src_y / img_height);
    
    // Bounds check - black if outside source image
    if (src_uv.x < 0.0 || src_uv.x > 1.0 || src_uv.y < 0.0 || src_uv.y > 1.0) {{
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }}
    
    vec4 color = texture2D(tex, src_uv);
    color.rgb = adjustColors(color.rgb);
    
    // Draw bbox if visible
    if (bbox_visible > 0.5 && bbox_w > 0.01 && bbox_h > 0.01) {{
        float border = 0.005;
        bool in_bbox = uv_for_bbox.x >= bbox_x && uv_for_bbox.x <= bbox_x + bbox_w &&
                       uv_for_bbox.y >= bbox_y && uv_for_bbox.y <= bbox_y + bbox_h;
        if (in_bbox) {{
            bool on_border = uv_for_bbox.x <= bbox_x + border || 
                             uv_for_bbox.x >= bbox_x + bbox_w - border ||
                             uv_for_bbox.y <= bbox_y + border || 
                             uv_for_bbox.y >= bbox_y + bbox_h - border;
            if (on_border) {{
                color = vec4(0.0, 1.0, 0.0, 1.0);
            }}
        }}
    }}
    
    gl_FragColor = color;
}}'''


# ============================================================================
# HELPER CLASSES
# ============================================================================

class FPSCounter:
    def __init__(self, name=""):
        self.name = name
        self.lock = Lock()
        self.frame_count = 0
        self.fps = 0.0
        self.last_time = time.time()
        self.total_frames = 0
    
    def tick(self):
        with self.lock:
            self.frame_count += 1
            self.total_frames += 1
            now = time.time()
            elapsed = now - self.last_time
            if elapsed >= 1.0:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.last_time = now
    
    def get_fps(self):
        with self.lock:
            return self.fps
    
    def get_total(self):
        with self.lock:
            return self.total_frames


class PerformanceMonitor:
    # CDSP clock reference: 19.2 MHz
    CDSP_CLOCK_HZ = 19200000
    
    def __init__(self):
        self.prev_cpu_total = 0
        self.prev_cpu_idle = 0
        self.cpu_percent = 0
        self.gpu_freq_mhz = 0
        self.gpu_busy_percent = 0
        self.cdsp_state = "N/A"
        self.prev_cdsp_duration = 0
        self.prev_cdsp_time = 0
        self.cdsp_load_percent = 0
    
    def update(self):
        self._update_cpu()
        self._update_gpu()
        self._update_cdsp()
    
    def _update_cpu(self):
        try:
            with open('/proc/stat', 'r') as f:
                parts = f.readline().split()
            total = sum(int(p) for p in parts[1:8])
            idle = int(parts[4])
            d_total = total - self.prev_cpu_total
            d_idle = idle - self.prev_cpu_idle
            self.prev_cpu_total = total
            self.prev_cpu_idle = idle
            if d_total > 0:
                self.cpu_percent = int(100 * (d_total - d_idle) / d_total)
        except:
            pass
    
    def _update_gpu(self):
        try:
            with open('/sys/class/kgsl/kgsl-3d0/gpuclk', 'r') as f:
                self.gpu_freq_mhz = int(f.read().strip()) // 1000000
        except:
            pass
        try:
            with open('/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage', 'r') as f:
                self.gpu_busy_percent = int(f.read().strip().replace('%', ''))
        except:
            pass
    
    def _update_cdsp(self):
        try:
            with open('/sys/class/remoteproc/remoteproc1/state', 'r') as f:
                self.cdsp_state = f.read().strip()
        except:
            self.cdsp_state = "N/A"
        
        try:
            with open('/sys/kernel/debug/qcom_stats/cdsp', 'r') as f:
                content = f.read()
                current_time = time.time()
                
                # Parse Accumulated Duration
                for line in content.split('\n'):
                    if line.startswith('Accumulated Duration:'):
                        duration = int(line.split(':')[1].strip())
                        
                        if self.prev_cdsp_time > 0:
                            dt = current_time - self.prev_cdsp_time
                            if dt > 0.1:  # At least 100ms between updates
                                d_duration = duration - self.prev_cdsp_duration
                                # Convert ticks to seconds: d_duration / 19.2MHz
                                # Then calculate load: (active_time / wall_time) * 100
                                active_sec = d_duration / self.CDSP_CLOCK_HZ
                                self.cdsp_load_percent = int(min(100, (active_sec / dt) * 100))
                        
                        self.prev_cdsp_duration = duration
                        self.prev_cdsp_time = current_time
                        break
        except:
            pass
    
    def get_cpu(self):
        return self.cpu_percent
    
    def get_gpu_freq(self):
        return self.gpu_freq_mhz
    
    def get_gpu_busy(self):
        return self.gpu_busy_percent
    
    def get_cdsp_state(self):
        return self.cdsp_state
    
    def get_cdsp_load(self):
        return self.cdsp_load_percent


class FaceQualityAnalyzer:
    """
    Analyzes face crop quality and classifies day/night using sun position.
    
    Day/Night Detection:
        Uses SunTimeClassifier based on system time and location.
        Returns 'day', 'night', or 'twilight'.
    
    Quality Assessment:
        - Size: minimum 112x112 for ArcFace
        
    Note: Sharpness is checked AFTER alignment on 112x112 face (in face_save_worker),
          not on the raw crop here.
    """
    
    def __init__(self, sun_time_classifier=None):
        self.sun_time_classifier = sun_time_classifier
        self.min_size = FACE_QUALITY_MIN_SIZE
    
    def analyze(self, face_crop_rgb, username=None):
        """
        Analyze face crop quality and day/night classification.
        
        Args:
            face_crop_rgb: RGB face crop (numpy array)
            username: Ignored (kept for API compatibility)
            
        Returns:
            dict with analysis results:
                - is_day: bool (True for day, False for night/twilight)
                - day_night: str ('day'|'night'|'twilight')
                - classification_method: str ('sun_time')
                - width: int
                - height: int
                - size_ok: bool
                - accepted: bool (= size_ok)
        """
        h, w = face_crop_rgb.shape[:2]
        
        # Day/Night classification using sun position
        if self.sun_time_classifier is not None:
            sun_result = self.sun_time_classifier.classify()
            day_night = sun_result['classification'].lower()  # 'day', 'night', 'twilight'
            is_day = (day_night == 'day')
            classification_result = {
                'classification_method': 'sun_time',
                'sun_time_details': f"sunrise={sun_result['sunrise']:.2f}h, sunset={sun_result['sunset']:.2f}h"
            }
        else:
            # Default to day if no classifier
            day_night = 'day'
            is_day = True
            classification_result = {
                'classification_method': 'default'
            }
        
        # Size check (sharpness checked later on aligned face)
        size_ok = (w >= self.min_size) and (h >= self.min_size)
        
        # Overall acceptance = size only (sharpness checked after alignment)
        accepted = size_ok
        
        result = {
            'is_day': is_day,
            'day_night': day_night,
            'width': w,
            'height': h,
            'size_ok': size_ok,
            'accepted': accepted
        }
        result.update(classification_result)
        
        return result


class FaceCropManager:
    """
    Manages face crop saving with quality-based folder structure.
    
    Folder Structure:
        Faces/
        ├── day/
        │   └── 2026-01-02_14-30-00/   # series timestamp
        │       ├── OK/                 # accepted faces
        │       │   └── 001_150x180_s145.jpg
        │       └── NOT_OK/             # rejected faces
        │           └── 002_80x90_s45.jpg
        └── night/
            └── ...
    
    Series Management:
        - New series folder on: first crop, day/night change, timeout
    """
    
    def __init__(self):
        self.lock = Lock()
        
        # Last known face bbox (for display)
        self.last_bbox = None
        
        # Final crops ready for saving (triple buffer)
        self.final_buffers = [[], [], []]  # 3 buffers
        self.active_buffer = 0  # Currently being filled
        self.saving_buffer = -1  # Currently being saved (-1 = none)
        
        # Statistics
        self.total_crops = 0
        self.total_saved = 0
        self.total_ok = 0
        self.total_not_ok = 0
        
        # Series management
        self.current_day_night = None  # 'day' or 'night'
        self.current_series_timestamp = None  # e.g. '2026-01-02_14-30-00'
        self.last_save_time = None  # for timeout detection
        self.series_count = 0
        self.series_image_count = 0  # images in current series
        
        # Ensure base output directories exist
        os.makedirs(os.path.join(FACES_OUTPUT_DIR, 'day'), exist_ok=True)
        os.makedirs(os.path.join(FACES_OUTPUT_DIR, 'night'), exist_ok=True)
    
    def update_last_bbox(self, bbox):
        """Update last known face bbox from inference."""
        with self.lock:
            self.last_bbox = bbox.copy() if bbox else None
    
    def get_buffer_for_saving(self):
        """Get full buffer for saving and switch to next buffer."""
        with self.lock:
            if len(self.final_buffers[self.active_buffer]) < FACE_CROP_BATCH_SIZE:
                return None
            
            # Switch buffers
            buffer_to_save = self.active_buffer
            self.saving_buffer = buffer_to_save
            
            # Find next free buffer
            for i in range(3):
                if i != buffer_to_save and i != self.saving_buffer:
                    self.active_buffer = i
                    break
            
            return self.final_buffers[buffer_to_save]
    
    def mark_buffer_saved(self, buffer_idx, ok_count, not_ok_count):
        """Mark buffer as saved and clear it."""
        with self.lock:
            count = len(self.final_buffers[buffer_idx])
            self.final_buffers[buffer_idx] = []
            self.total_saved += count
            self.total_ok += ok_count
            self.total_not_ok += not_ok_count
            self.saving_buffer = -1
    
    def _check_new_series_needed(self, day_night):
        """Check if new series folder is needed."""
        now = time.time()
        
        # First series
        if self.current_series_timestamp is None:
            return True
        
        # Day/night/twilight changed
        if self.current_day_night != day_night:
            return True
        
        # Timeout (no saves for N seconds)
        if self.last_save_time is not None:
            if (now - self.last_save_time) > FACE_QUALITY_SERIES_TIMEOUT:
                return True
        
        return False
    
    def get_save_path(self, day_night, accepted, width, height):
        """
        Get full path for saving a face crop.
        NOTE: This method is deprecated - face_save_worker handles paths directly.
        
        Args:
            day_night: 'day', 'night', or 'twilight'
            accepted: True for size OK, False for size too small
            width, height: face dimensions
            
        Returns:
            Full path to save the image
        """
        with self.lock:
            # Use numbered folder names
            ok_status = '6_OK' if accepted else '1_NO_SIZE'
            
            # Check if new series needed
            if self._check_new_series_needed(day_night):
                self.current_day_night = day_night
                self.current_series_timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
                self.series_count += 1
                self.series_image_count = 0
                print(f"\n[FACES] New series: {day_night}/{self.current_series_timestamp}")
            
            # Build path
            series_dir = os.path.join(
                FACES_OUTPUT_DIR, 
                day_night, 
                self.current_series_timestamp,
                ok_status
            )
            os.makedirs(series_dir, exist_ok=True)
            
            # Filename: {seq}_{WxH}.jpg (no sharpness - checked later on aligned face)
            self.series_image_count += 1
            filename = f"{self.series_image_count:04d}_{width}x{height}.jpg"
            
            self.last_save_time = time.time()
            
            return os.path.join(series_dir, filename)
    
    def get_stats(self):
        """Get statistics."""
        with self.lock:
            return {
                'active_buffer': len(self.final_buffers[self.active_buffer]),
                'total_crops': self.total_crops,
                'total_saved': self.total_saved,
                'total_ok': self.total_ok,
                'total_not_ok': self.total_not_ok,
                'series_count': self.series_count
            }


# ============================================================================
# KALMAN PREDICTOR FOR FACE TRACKING
# ============================================================================

class KalmanPredictor:
    """
    Kalman filter for predicting face bbox position.
    
    State: [cx, cy, w, h, vx, vy] - center position, size, velocity
    Measurement: [cx, cy, w, h] - from inference
    
    Requires MIN_MEASUREMENTS before predictions are valid.
    Uses PTS for accurate dt calculation.
    
    Features:
    - Velocity-based dynamic margins (symmetric, all directions)
    - Cold start detection for sudden movement after stationary period
    
    Parameters loaded from config.yaml [kalman] section.
    """
    
    def __init__(self):
        # Parameters from config
        self.min_measurements = KALMAN_MIN_MEASUREMENTS
        self.default_frame_interval = KALMAN_FRAME_INTERVAL_MS * 1_000_000  # ms to ns
        self.max_uncertainty = KALMAN_MAX_UNCERTAINTY
        self.safety_margin = KALMAN_SAFETY_MARGIN
        self.velocity_damping = KALMAN_VELOCITY_DAMPING
        
        # Velocity-based margins
        self.velocity_margin_gain = KALMAN_VELOCITY_MARGIN_GAIN
        self.max_velocity_margin = KALMAN_MAX_VELOCITY_MARGIN
        
        # Cold start detection
        self.cold_start_frames = KALMAN_COLD_START_FRAMES
        self.cold_start_speed_threshold = KALMAN_COLD_START_SPEED_THRESHOLD
        self.cold_start_innovation_threshold = KALMAN_COLD_START_INNOVATION_THRESHOLD
        self.cold_start_margin_bonus = KALMAN_COLD_START_MARGIN_BONUS
        self.cold_start_boost_frames = KALMAN_COLD_START_BOOST_FRAMES
        
        # Cold start state
        self.low_speed_frame_count = 0  # Frames with speed below threshold
        self.cold_start_boost_remaining = 0  # Frames of boost left after trigger
        self.last_innovation = 0.0  # For cold start detection
        
        self.initialized = False
        self.history = []  # [(pts, bbox), ...] - for initialization
        self.last_pts = 0
        self.measurement_count = 0
        
        # State: [cx, cy, w, h, vx, vy]
        self.x = np.zeros(6, dtype=np.float64)
        
        # State covariance
        self.P = np.eye(6, dtype=np.float64) * 1000
        
        # Process noise covariance (tuned for face tracking)
        # Higher values = faster reaction to movement changes
        # [cx, cy, w, h, vx, vy]
        # Q[w,h] = 50 (was 10) - faster adaptation to size changes during head rotation
        self.Q_base = np.diag([50, 50, 50, 50, 1000, 1000]).astype(np.float64)
        
        # Measurement noise covariance (trust detection accuracy)
        # Lower values = stronger "sticking" to detections
        self.R = np.diag([5, 5, 5, 5]).astype(np.float64)
        
        # Measurement matrix H: z = H @ x
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0]
        ], dtype=np.float64)
        
        # Debug
        self.last_prediction = None
        self.predictions_made = 0
        self.updates_made = 0
    
    def _bbox_to_state(self, bbox):
        """Convert bbox dict to measurement vector [cx, cy, w, h]."""
        x = bbox['x_cam']
        y = bbox['y_cam']
        w = bbox['w_cam']
        h = bbox['h_cam']
        cx = x + w / 2
        cy = y + h / 2
        return np.array([cx, cy, w, h], dtype=np.float64)
    
    def _state_to_bbox(self, state):
        """Convert state vector to bbox dict."""
        cx, cy, w, h = state[:4]
        return {
            'x_cam': int(cx - w / 2),
            'y_cam': int(cy - h / 2),
            'w_cam': int(w),
            'h_cam': int(h)
        }
    
    def _make_F(self, dt_sec):
        """Create state transition matrix for given dt with velocity damping."""
        F = np.eye(6, dtype=np.float64)
        F[0, 4] = dt_sec  # cx += vx * dt
        F[1, 5] = dt_sec  # cy += vy * dt
        # Velocity damping - reduces overshoot when face stops
        F[4, 4] = self.velocity_damping
        F[5, 5] = self.velocity_damping
        return F
    
    def add_measurement(self, pts, bbox):
        """Add measurement for initialization phase."""
        self.history.append((pts, bbox))
        
        if len(self.history) >= self.min_measurements:
            self._initialize_from_history()
    
    def _initialize_from_history(self):
        """Initialize Kalman state from measurement history."""
        if len(self.history) < self.min_measurements:
            return
        
        # Use last measurement as initial state
        last_pts, last_bbox = self.history[-1]
        z = self._bbox_to_state(last_bbox)
        
        # Estimate velocity from history
        first_pts, first_bbox = self.history[0]
        z_first = self._bbox_to_state(first_bbox)
        
        dt_total = (last_pts - first_pts) / 1e9  # Convert ns to sec
        if dt_total > 0.01:  # At least 10ms
            vx = (z[0] - z_first[0]) / dt_total
            vy = (z[1] - z_first[1]) / dt_total
        else:
            vx, vy = 0, 0
        
        # Initialize state
        self.x = np.array([z[0], z[1], z[2], z[3], vx, vy], dtype=np.float64)
        self.last_pts = last_pts
        self.initialized = True
        self.measurement_count = len(self.history)
        self.history = []  # Clear history
        
        print(f"[KALMAN] Initialized: cx={z[0]:.0f} cy={z[1]:.0f} w={z[2]:.0f} h={z[3]:.0f} vx={vx:.1f} vy={vy:.1f}")
    
    def update(self, pts, bbox):
        """
        Update Kalman filter with new measurement.
        
        Args:
            pts: Frame PTS in nanoseconds
            bbox: dict with x_cam, y_cam, w_cam, h_cam
        """
        if not self.initialized:
            self.add_measurement(pts, bbox)
            return
        
        # Calculate dt from PTS
        dt_ns = pts - self.last_pts
        if dt_ns <= 0:
            dt_ns = self.default_frame_interval
        dt_sec = dt_ns / 1e9
        
        # Predict step
        F = self._make_F(dt_sec)
        Q = self.Q_base * dt_sec
        
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        
        # Update step
        z = self._bbox_to_state(bbox)
        y = z - self.H @ x_pred  # Innovation
        S = self.H @ P_pred @ self.H.T + self.R  # Innovation covariance
        K = P_pred @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        
        self.x = x_pred + K @ y
        self.P = (np.eye(6) - K @ self.H) @ P_pred
        
        self.last_pts = pts
        self.measurement_count += 1
        self.updates_made += 1
        
        # === Cold start detection (normalized by bbox size) ===
        # Get current bbox width for normalization
        bbox_width = self.x[2]  # w from state
        if bbox_width < 10:
            bbox_width = 10  # Safety floor
        
        # Track innovation magnitude normalized by bbox size
        innovation_px = np.sqrt(y[0]**2 + y[1]**2)  # Position innovation in pixels
        self.last_innovation = innovation_px / bbox_width  # Normalized (bbox units)
        
        # Track how long normalized speed has been low
        speed_px = np.sqrt(self.x[4]**2 + self.x[5]**2)
        normalized_speed = speed_px / bbox_width  # In bbox units per frame
        
        if normalized_speed < self.cold_start_speed_threshold:
            self.low_speed_frame_count += 1
        else:
            self.low_speed_frame_count = 0
        
        # Detect cold start: was stationary, now large innovation
        if (self.low_speed_frame_count >= self.cold_start_frames and 
            self.last_innovation > self.cold_start_innovation_threshold):
            # Trigger cold start boost
            self.cold_start_boost_remaining = self.cold_start_boost_frames
            self.low_speed_frame_count = 0  # Reset counter
            print(f"[KALMAN] Cold start detected! Innovation={self.last_innovation:.1%} bbox, "
                  f"boosting margin for {self.cold_start_boost_frames} frames")
        
        # Decrement boost counter
        if self.cold_start_boost_remaining > 0:
            self.cold_start_boost_remaining -= 1
    
    def predict(self, dt_ns=None):
        """
        Predict bbox for future frame.
        
        Args:
            dt_ns: Time delta in nanoseconds (default: one frame interval)
            
        Returns:
            dict with x_cam, y_cam, w_cam, h_cam or None if not ready
        """
        if not self.initialized:
            return None
        
        if dt_ns is None:
            dt_ns = self.default_frame_interval
        dt_sec = dt_ns / 1e9
        
        # Predict state
        F = self._make_F(dt_sec)
        x_pred = F @ self.x
        
        # Predict covariance (for uncertainty check)
        Q = self.Q_base * dt_sec
        P_pred = F @ self.P @ F.T + Q
        
        # Check uncertainty
        uncertainty = np.sqrt(P_pred[0, 0] + P_pred[1, 1])
        if uncertainty > self.max_uncertainty:
            return None
        
        bbox = self._state_to_bbox(x_pred)
        self.last_prediction = bbox
        self.predictions_made += 1
        
        return bbox
    
    def predict_for_pts(self, target_pts):
        """
        Predict face position at specific PTS (video timeline).
        
        This is the key method for latency compensation:
        - Kalman state is updated at detection PTS (past)
        - We predict forward/backward to target PTS (crop frame)
        
        Args:
            target_pts: PTS of frame we want to crop (nanoseconds)
            
        Returns:
            dict with x_cam, y_cam, w_cam, h_cam or None if not ready
        """
        if not self.initialized:
            return None
        
        # dt from last known state to target frame
        # Can be positive (predict forward) or negative (interpolate back)
        dt_ns = target_pts - self.last_pts
        dt_sec = dt_ns / 1e9
        
        # Clamp extreme dt values (safety)
        dt_sec = max(-1.0, min(1.0, dt_sec))  # Max 1 second forward/backward
        
        # Predict state at target_pts
        F = self._make_F(dt_sec)
        x_pred = F @ self.x
        
        # Predict covariance for uncertainty check
        Q = self.Q_base * abs(dt_sec)
        P_pred = F @ self.P @ F.T + Q
        
        # Check uncertainty
        uncertainty = np.sqrt(P_pred[0, 0] + P_pred[1, 1])
        if uncertainty > self.max_uncertainty:
            return None
        
        bbox = self._state_to_bbox(x_pred)
        self.last_prediction = bbox
        self.predictions_made += 1
        
        return bbox
    
    def get_safe_crop(self, predicted_bbox):
        """
        Get crop region with velocity-based dynamic margins.
        
        Margins scale with normalized speed (speed_px / bbox_width).
        This makes margins independent of distance from camera!
        
        Asymmetric margins:
        - Horizontal (left/right): full margin
        - Vertical (top/bottom): half margin (face is taller than wide)
        
        Cold start: Extra margin when face starts moving after being stationary.
        
        Args:
            predicted_bbox: dict from predict()
            
        Returns:
            dict with x, y, w, h (in camera pixels) or None
        """
        if predicted_bbox is None:
            return None
        
        x = predicted_bbox['x_cam']
        y = predicted_bbox['y_cam']
        w = predicted_bbox['w_cam']
        h = predicted_bbox['h_cam']
        
        # Get current speed from Kalman state, normalized by bbox width
        vx = self.x[4]
        vy = self.x[5]
        speed_px = np.sqrt(vx**2 + vy**2)  # pixels/frame
        
        bbox_width = w if w > 10 else 10  # Safety floor
        normalized_speed = speed_px / bbox_width  # bbox units per frame
        
        # Calculate velocity-based margin addition (normalized)
        # Higher normalized speed = more margin
        velocity_margin = min(normalized_speed * self.velocity_margin_gain, self.max_velocity_margin)
        
        # Total margin = base + velocity-based
        total_margin = self.safety_margin + velocity_margin
        
        # Add cold start bonus if active
        if self.cold_start_boost_remaining > 0:
            total_margin += self.cold_start_margin_bonus
        
        # Asymmetric margins:
        # - Horizontal (left/right): full margin
        # - Vertical (top/bottom): half margin (face aspect ratio optimization)
        margin_x = total_margin
        margin_y = total_margin / 2.0
        
        # Apply asymmetric margins
        crop_x = max(0, x - int(w * margin_x))
        crop_y = max(0, y - int(h * margin_y))
        
        # Right and bottom edges
        crop_x2 = min(WIDTH, x + w + int(w * margin_x))
        crop_y2 = min(HEIGHT, y + h + int(h * margin_y))
        
        crop_w = crop_x2 - crop_x
        crop_h = crop_y2 - crop_y
        
        return {
            'x': crop_x,
            'y': crop_y,
            'w': crop_w,
            'h': crop_h
        }
    
    def get_crop_uv(self, safe_crop):
        """
        Convert safe_crop to UV coordinates (0-1) for shader.
        
        Returns:
            tuple (crop_x_uv, crop_y_uv, crop_w_uv, crop_h_uv) or None
        """
        if safe_crop is None:
            return None
        
        crop_x_uv = safe_crop['x'] / WIDTH
        crop_y_uv = safe_crop['y'] / HEIGHT
        crop_w_uv = safe_crop['w'] / WIDTH
        crop_h_uv = safe_crop['h'] / HEIGHT
        
        return (crop_x_uv, crop_y_uv, crop_w_uv, crop_h_uv)
    
    def reset(self):
        """Reset Kalman filter (e.g., when face is lost)."""
        self.initialized = False
        self.history = []
        self.last_pts = 0
        self.measurement_count = 0
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 1000
        self.last_prediction = None
        
        # Reset cold start state
        self.low_speed_frame_count = 0
        self.cold_start_boost_remaining = 0
        self.last_innovation = 0.0
        
        print("[KALMAN] Reset")
    
    def is_ready(self):
        """Check if predictor is ready to make predictions."""
        return self.initialized and self.measurement_count >= self.min_measurements
    
    def get_stats(self):
        """Get debug statistics."""
        uncertainty = 0
        speed = 0
        if self.initialized:
            uncertainty = np.sqrt(self.P[0, 0] + self.P[1, 1])
            speed = np.sqrt(self.x[4]**2 + self.x[5]**2)
        return {
            'ready': self.is_ready(),
            'measurements': self.measurement_count,
            'predictions': self.predictions_made,
            'updates': self.updates_made,
            'uncertainty': uncertainty,
            'speed': speed,
            'low_speed_frames': self.low_speed_frame_count,
            'cold_start_boost': self.cold_start_boost_remaining,
            'last_innovation': self.last_innovation
        }


# ============================================================================
# ARCFACE BIOMETRIC - ANCHOR MANAGER
# ============================================================================

class AnchorManager:
    """
    Manages anchor embeddings for biometric recognition.
    
    Loads anchor images from:
        Anchors/{user_name}/Day/*.jpg
        Anchors/{user_name}/Night/*.jpg
    
    At startup, processes each anchor through HRNet + ArcFace alignment + embedding.
    Stores normalized embeddings for fast cosine similarity matching.
    """
    
    def __init__(self, anchors_dir: str, hrnet_inference, arcface_inference):
        """
        Initialize AnchorManager.
        
        Args:
            anchors_dir: Path to Anchors folder
            hrnet_inference: HRNetInference instance (for landmarks)
            arcface_inference: ArcFaceInference instance (for embeddings)
        """
        self.anchors_dir = anchors_dir
        self.hrnet = hrnet_inference
        self.arcface = arcface_inference
        
        # Anchor database: {user_name: {'Day': [embeddings], 'Night': [embeddings]}}
        self.anchors = {}
        
        # Statistics
        self.total_anchors = 0
        self.total_users = 0
        self.failed_anchors = 0
    
    def load_anchors(self) -> bool:
        """
        Load and process all anchors from disk.
        
        Returns:
            True if at least one anchor was loaded successfully
        """
        if not os.path.exists(self.anchors_dir):
            print(f"[ANCHOR] WARNING: Anchors directory not found: {self.anchors_dir}")
            return False
        
        if self.hrnet is None or self.arcface is None:
            print(f"[ANCHOR] ERROR: HRNet or ArcFace not available")
            return False
        
        print(f"[ANCHOR] Loading anchors from: {self.anchors_dir}")
        
        # ArcFace reference points for alignment
        arcface_ref = np.array([
            ARCFACE_REF_LEFT_EYE,
            ARCFACE_REF_RIGHT_EYE,
            ARCFACE_REF_NOSE,
            ARCFACE_REF_MOUTH_LEFT,
            ARCFACE_REF_MOUTH_RIGHT
        ], dtype=np.float32)
        
        # Scan user folders
        user_folders = [d for d in os.listdir(self.anchors_dir) 
                       if os.path.isdir(os.path.join(self.anchors_dir, d)) and not d.startswith('.')]
        
        for user_name in sorted(user_folders):
            user_path = os.path.join(self.anchors_dir, user_name)
            self.anchors[user_name] = {'Day': [], 'Night': []}
            
            for time_folder in ['Day', 'Night']:
                folder_path = os.path.join(user_path, time_folder)
                if not os.path.exists(folder_path):
                    continue
                
                # Find image files
                image_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    image_files.extend(glob(os.path.join(folder_path, ext)))
                
                for img_path in sorted(image_files):
                    embedding = self._process_anchor_image(img_path, arcface_ref)
                    if embedding is not None:
                        self.anchors[user_name][time_folder].append(embedding)
                        self.total_anchors += 1
                    else:
                        self.failed_anchors += 1
            
            # Count user if has any embeddings
            day_count = len(self.anchors[user_name]['Day'])
            night_count = len(self.anchors[user_name]['Night'])
            if day_count > 0 or night_count > 0:
                self.total_users += 1
                print(f"[ANCHOR] {user_name}: Day={day_count}, Night={night_count}")
        
        print(f"[ANCHOR] Loaded {self.total_anchors} anchors for {self.total_users} users "
              f"(failed: {self.failed_anchors})")
        
        # ============================================================
        # DIAGNOSTIC: Analyze anchor embeddings
        # ============================================================
        if self.total_anchors > 0:
            print(f"[ANCHOR-DIAG] === ANCHOR EMBEDDING ANALYSIS ===")
            all_anchor_embeddings = []
            
            for user_name, user_anchors in self.anchors.items():
                for time_folder in ['Day', 'Night']:
                    embeddings = user_anchors.get(time_folder, [])
                    for emb in embeddings:
                        all_anchor_embeddings.append(emb)
                        
                    if len(embeddings) >= 2:
                        # Compute intra-anchor similarity (same person, same time)
                        sims = []
                        for i in range(len(embeddings)):
                            for j in range(i+1, len(embeddings)):
                                sim = float(np.dot(embeddings[i], embeddings[j]))
                                sims.append(sim)
                        if sims:
                            print(f"[ANCHOR-DIAG] {user_name}/{time_folder}: "
                                  f"intra-similarity min={min(sims):.4f}, max={max(sims):.4f}, "
                                  f"mean={np.mean(sims):.4f} ({len(embeddings)} anchors)")
            
            # Compute cross-anchor similarity if multiple anchors
            if len(all_anchor_embeddings) >= 2:
                cross_sims = []
                for i in range(min(len(all_anchor_embeddings), 10)):  # Limit to first 10
                    for j in range(i+1, min(len(all_anchor_embeddings), 10)):
                        sim = float(np.dot(all_anchor_embeddings[i], all_anchor_embeddings[j]))
                        cross_sims.append(sim)
                
                if cross_sims:
                    print(f"[ANCHOR-DIAG] Cross-anchor similarity (first 10): "
                          f"min={min(cross_sims):.4f}, max={max(cross_sims):.4f}, "
                          f"mean={np.mean(cross_sims):.4f}")
                    
                    # WARNING if all anchors are too similar
                    if min(cross_sims) > 0.95:
                        print(f"[ANCHOR-DIAG] ⚠️ WARNING: All anchor embeddings are very similar! "
                              f"Possible model collapse!")
            
            # Check anchor norms
            norms = [float(np.linalg.norm(e)) for e in all_anchor_embeddings]
            print(f"[ANCHOR-DIAG] Anchor L2 norms: min={min(norms):.4f}, max={max(norms):.4f}, "
                  f"mean={np.mean(norms):.4f} (should be ~1.0)")
            
            # Sample anchor statistics
            sample_emb = all_anchor_embeddings[0]
            print(f"[ANCHOR-DIAG] Sample anchor[0] stats: "
                  f"min={float(sample_emb.min()):.4f}, max={float(sample_emb.max()):.4f}, "
                  f"mean={float(sample_emb.mean()):.4f}, std={float(sample_emb.std()):.4f}")
            
            print(f"[ANCHOR-DIAG] ================================")
        # ============================================================
        
        return self.total_anchors > 0
    
    def _process_anchor_image(self, img_path: str, arcface_ref: np.ndarray) -> Optional[np.ndarray]:
        """
        Process single anchor image: load -> HRNet -> align -> ArcFace -> embedding.
        
        Args:
            img_path: Path to anchor image
            arcface_ref: ArcFace reference points [5, 2]
            
        Returns:
            L2-normalized embedding float32[512] or None on failure
        """
        try:
            # Load image
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                print(f"[ANCHOR] Failed to load: {img_path}")
                return None
            
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            # Preprocess for HRNet (pad to square, resize to 256x256)
            img_256, pad_info = preprocess_for_hrnet(img_rgb)
            
            # Run HRNet
            heatmaps = self.hrnet.infer(img_256)
            if heatmaps is None:
                print(f"[ANCHOR] HRNet failed: {img_path}")
                return None
            
            # Extract 5 landmarks from heatmaps (simplified - use peak detection)
            landmarks_5 = self._extract_landmarks_from_heatmaps(heatmaps, pad_info, w, h)
            if landmarks_5 is None:
                print(f"[ANCHOR] Landmark extraction failed: {img_path}")
                return None
            
            # Align face
            tform, _ = cv2.estimateAffinePartial2D(landmarks_5, arcface_ref, method=cv2.LMEDS)
            if tform is None:
                print(f"[ANCHOR] Alignment failed: {img_path}")
                return None
            
            aligned_face = cv2.warpAffine(
                img_rgb, tform,
                (ARCFACE_OUTPUT_SIZE, ARCFACE_OUTPUT_SIZE),
                flags=cv2.INTER_LINEAR
            )
            
            # Get embedding
            embedding = self.arcface.infer(aligned_face)
            if embedding is None:
                print(f"[ANCHOR] ArcFace failed: {img_path}")
                return None
            
            return embedding
            
        except Exception as e:
            print(f"[ANCHOR] Error processing {img_path}: {e}")
            return None
    
    def _extract_landmarks_from_heatmaps(self, heatmaps: np.ndarray, pad_info: dict, 
                                         orig_w: int, orig_h: int) -> Optional[np.ndarray]:
        """
        Extract 5 ArcFace landmarks from HRNet heatmaps.
        
        Uses COFW landmark indices from config.
        """
        try:
            # Dequantize heatmaps
            heatmaps_float = HRNET_OUTPUT_SCALE * (heatmaps.astype(np.float32) - HRNET_OUTPUT_ZERO_POINT)
            
            # COFW landmark indices for 5-point landmarks
            # From config: left_eye corners (8,10), right_eye corners (9,11), nose_tip (20), mouth corners (22,23)
            left_eye_indices = [8, 10, 12, 13]   # left eye corners + top/bottom
            right_eye_indices = [9, 11, 14, 15]  # right eye corners + top/bottom
            nose_index = 20
            mouth_left_index = 22
            mouth_right_index = 23
            
            def get_landmark_from_heatmap(hm_idx):
                """Get landmark position from single heatmap using peak detection."""
                hm = heatmaps_float[hm_idx]
                # Find peak
                max_idx = np.argmax(hm)
                y_hm, x_hm = np.unravel_index(max_idx, hm.shape)
                
                # Sub-pixel refinement using weighted average around peak
                y_start = max(0, y_hm - 1)
                y_end = min(hm.shape[0], y_hm + 2)
                x_start = max(0, x_hm - 1)
                x_end = min(hm.shape[1], x_hm + 2)
                
                region = hm[y_start:y_end, x_start:x_end]
                region = np.maximum(region, 0)  # Ensure positive
                total = region.sum()
                
                if total > 0:
                    yy, xx = np.meshgrid(
                        np.arange(y_start, y_end),
                        np.arange(x_start, x_end),
                        indexing='ij'
                    )
                    y_sub = (yy * region).sum() / total
                    x_sub = (xx * region).sum() / total
                else:
                    y_sub, x_sub = y_hm, x_hm
                
                # Scale from heatmap (64x64) to HRNet input (256x256)
                scale = HRNET_INPUT_SIZE / HRNET_HEATMAP_SIZE
                x_256 = x_sub * scale
                y_256 = y_sub * scale
                
                # Map back to original image coordinates
                padded_size = pad_info['padded_size']
                pad_x = pad_info['pad_x']
                pad_y = pad_info['pad_y']
                
                # Scale from 256 to padded size
                x_padded = x_256 * padded_size / HRNET_INPUT_SIZE
                y_padded = y_256 * padded_size / HRNET_INPUT_SIZE
                
                # Remove padding offset
                x_orig = x_padded - pad_x
                y_orig = y_padded - pad_y
                
                return x_orig, y_orig
            
            def get_eye_center(indices):
                """Get eye center from multiple landmark indices."""
                points = [get_landmark_from_heatmap(i) for i in indices]
                x = np.mean([p[0] for p in points])
                y = np.mean([p[1] for p in points])
                return x, y
            
            # Extract 5 landmarks
            left_eye = get_eye_center(left_eye_indices)
            right_eye = get_eye_center(right_eye_indices)
            nose = get_landmark_from_heatmap(nose_index)
            mouth_left = get_landmark_from_heatmap(mouth_left_index)
            mouth_right = get_landmark_from_heatmap(mouth_right_index)
            
            landmarks_5 = np.array([
                left_eye,
                right_eye,
                nose,
                mouth_left,
                mouth_right
            ], dtype=np.float32)
            
            return landmarks_5
            
        except Exception as e:
            print(f"[ANCHOR] Landmark extraction error: {e}")
            return None
    
    def get_anchors_for_time(self, time_of_day: str) -> dict:
        """
        Get relevant anchors based on time of day.
        
        Args:
            time_of_day: 'day', 'night', or 'twilight'
            
        Returns:
            Dict {user_name: [embeddings]} with relevant anchors
        """
        result = {}
        
        if time_of_day == 'day':
            folders = ['Day']
        elif time_of_day == 'night':
            folders = ['Night']
        else:  # twilight
            folders = ['Day', 'Night']
        
        for user_name, user_anchors in self.anchors.items():
            embeddings = []
            for folder in folders:
                embeddings.extend(user_anchors.get(folder, []))
            if embeddings:
                result[user_name] = embeddings
        
        return result


class BiometricMatcher:
    """
    Matches face embeddings against anchor database.
    """
    
    def __init__(self, anchor_manager: AnchorManager):
        self.anchor_manager = anchor_manager
        
        # Statistics
        self.total_matches = 0
        self.total_comparisons = 0
        
        # ============================================================
        # DIAGNOSTIC: Track score distribution
        # ============================================================
        self._diag_scores = []  # All scores for histogram
        self._diag_match_count = 0
        self._diag_last_embedding = None
        # ============================================================
    
    def match(self, embedding: np.ndarray, time_of_day: str) -> tuple:
        """
        Match embedding against anchors.
        
        Args:
            embedding: L2-normalized float32[512] embedding
            time_of_day: 'day', 'night', or 'twilight'
            
        Returns:
            tuple: (matched_user, best_score) or (None, best_score) if no match
        """
        # Get threshold based on time of day
        if time_of_day == 'day':
            threshold = ARCFACE_BIOMETRIC_THRESHOLD_DAY
        elif time_of_day == 'night':
            threshold = ARCFACE_BIOMETRIC_THRESHOLD_NIGHT
        else:
            threshold = ARCFACE_BIOMETRIC_THRESHOLD_TWILIGHT
        
        # Get relevant anchors
        anchors = self.anchor_manager.get_anchors_for_time(time_of_day)
        
        if not anchors:
            return None, 0.0
        
        best_user = None
        best_score = -1.0
        
        # ============================================================
        # DIAGNOSTIC: Collect all scores for this embedding
        # ============================================================
        all_scores_this_match = []
        # ============================================================
        
        for user_name, user_embeddings in anchors.items():
            for anchor_embedding in user_embeddings:
                # Cosine similarity (embeddings are L2 normalized)
                score = float(np.dot(embedding, anchor_embedding))
                self.total_comparisons += 1
                
                # ============================================================
                # DIAGNOSTIC: Collect score
                # ============================================================
                all_scores_this_match.append(score)
                self._diag_scores.append(score)
                # ============================================================
                
                if score > best_score:
                    best_score = score
                    best_user = user_name
        
        # ============================================================
        # DIAGNOSTIC: Analyze this match
        # ============================================================
        self._diag_match_count += 1
        
        # Log detailed info for first 10 matches and every 25th
        if self._diag_match_count <= 10 or self._diag_match_count % 25 == 0:
            scores_arr = np.array(all_scores_this_match)
            scores_min = float(scores_arr.min())
            scores_max = float(scores_arr.max())
            scores_mean = float(scores_arr.mean())
            scores_std = float(scores_arr.std())
            
            # Check embedding norm (should be ~1.0 if properly L2 normalized)
            emb_norm = float(np.linalg.norm(embedding))
            
            print(f"[BIOMETRIC-DIAG] Match #{self._diag_match_count} ({time_of_day}): "
                  f"scores=[{scores_min:.4f}, {scores_max:.4f}], mean={scores_mean:.4f}, std={scores_std:.4f}, "
                  f"threshold={threshold:.2f}, emb_norm={emb_norm:.4f}")
            
            # Compare with previous embedding
            if self._diag_last_embedding is not None:
                inter_emb_sim = float(np.dot(embedding, self._diag_last_embedding))
                print(f"[BIOMETRIC-DIAG]   -> Inter-frame embedding similarity: {inter_emb_sim:.4f}")
                
                if inter_emb_sim > 0.995:
                    print(f"[BIOMETRIC-DIAG]   ⚠️ WARNING: Embeddings between frames nearly identical!")
            
            self._diag_last_embedding = embedding.copy()
        
        # Every 100 matches, print histogram summary
        if self._diag_match_count % 100 == 0 and len(self._diag_scores) > 0:
            all_scores = np.array(self._diag_scores)
            bins = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
            hist, _ = np.histogram(all_scores, bins=bins)
            
            print(f"[BIOMETRIC-DIAG] === SCORE HISTOGRAM after {self._diag_match_count} matches ===")
            for i in range(len(bins)-1):
                pct = 100.0 * hist[i] / len(all_scores)
                bar = '█' * int(pct / 2)
                print(f"[BIOMETRIC-DIAG]   {bins[i]:.2f}-{bins[i+1]:.2f}: {hist[i]:5d} ({pct:5.1f}%) {bar}")
            print(f"[BIOMETRIC-DIAG]   Total scores: {len(all_scores)}, "
                  f"mean={float(all_scores.mean()):.4f}, std={float(all_scores.std()):.4f}")
            
            # Clear old scores to prevent memory growth
            self._diag_scores = self._diag_scores[-1000:]
        # ============================================================
        
        if best_score >= threshold:
            self.total_matches += 1
            return best_user, best_score
        
        return None, best_score
    
    def get_stats(self) -> dict:
        return {
            'total_matches': self.total_matches,
            'total_comparisons': self.total_comparisons
        }


# ============================================================================
# MULTI-FACE TRACKING
# ============================================================================

class FaceTracker:
    """
    Single face tracker with Kalman filter, crop buffer, and landmark processor.
    
    States:
        TRACKING: Face detected, Kalman updating, crops being saved
        GRACE_PERIOD: Face lost temporarily, Kalman predicting, no crops
        LOST: Grace period expired, ready for flush and removal
    """
    
    TRACKING = 'TRACKING'
    GRACE_PERIOD = 'GRACE_PERIOD'
    LOST = 'LOST'
    
    # Biometric debug sliding window size
    BIOMETRIC_WINDOW_SIZE = 5
    BIOMETRIC_TOP_MAXES = 3
    
    def __init__(self, tracker_id, initial_detection, initial_pts, landmark_processor_config=None):
        self.tracker_id = tracker_id
        self.kalman = KalmanPredictor()
        self.buffer = []  # Crops waiting to be saved
        
        # State
        self.state = self.TRACKING
        self.frames_without_detection = 0
        
        # Series info (set on first crop)
        self.series_timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.series_day_night = None  # Set by first quality analysis
        self.series_image_count = 0
        
        # Last known detection (for cold start matching)
        self.last_detection = initial_detection.copy()
        self.last_pts = initial_pts
        
        # Initialize Kalman with first detection
        self.kalman.add_measurement(initial_pts, initial_detection)
        
        # Initialize FaceLandmarkProcessor for this tracker
        self.landmark_processor = None
        if landmark_processor_config is not None:
            self.landmark_processor = FaceLandmarkProcessor(landmark_processor_config)
        
        # Biometric recognition state
        self.biometric_matches = {}      # {user_name: count}
        self.biometric_attempts = 0      # Total ArcFace inference attempts
        self.biometric_best_score = 0.0  # Best similarity score seen
        self.biometric_best_user = None  # User with best score
        self.biometric_score_sum = 0.0   # Sum of all scores (for average)
        
        # === NEW: Sliding window for real-time debug ===
        self.biometric_scores_window = []  # Last N scores (sliding window)
        self.biometric_window_maxes = []   # Top 3 max values from any complete window
        self.biometric_current_user = None # Current identified user (from last match)
        
        # Door access control - send signal only once per tracker
        self.door_signal_sent = False
    
    def add_biometric_result(self, matched_user: str, score: float):
        """
        Record a biometric matching result.
        
        Args:
            matched_user: User name if matched (above threshold), or None
            score: Similarity score (regardless of threshold)
        """
        self.biometric_attempts += 1
        self.biometric_score_sum += score
        
        # Track best score ever seen
        if score > self.biometric_best_score:
            self.biometric_best_score = score
            self.biometric_best_user = matched_user if matched_user else self.biometric_best_user
        
        # Count matches by user
        if matched_user is not None:
            if matched_user not in self.biometric_matches:
                self.biometric_matches[matched_user] = 0
            self.biometric_matches[matched_user] += 1
            self.biometric_current_user = matched_user
        
        # === NEW: Update sliding window ===
        self.biometric_scores_window.append(score)
        
        # Keep only last WINDOW_SIZE scores
        if len(self.biometric_scores_window) > self.BIOMETRIC_WINDOW_SIZE:
            self.biometric_scores_window.pop(0)
        
        # When we have a full window, track max
        if len(self.biometric_scores_window) == self.BIOMETRIC_WINDOW_SIZE:
            window_max = max(self.biometric_scores_window)
            
            # Add to top maxes if qualifies
            self.biometric_window_maxes.append(window_max)
            # Keep only top 3 maxes (sorted descending)
            self.biometric_window_maxes = sorted(self.biometric_window_maxes, reverse=True)[:self.BIOMETRIC_TOP_MAXES]
    
    def get_biometric_debug_line(self) -> str:
        """
        Get real-time debug line for biometric status.
        
        Returns:
            Format: "User_1 67%: 0.52 ; 0.48 ; 0.55 ; 0.51 ; 0.49  MAX: 0.55 ; 0.53 ; 0.51"
            Or:     "waiting" if tracker exists but no biometric data yet
        """
        if self.biometric_attempts == 0:
            return "waiting"
        
        # Current user and match rate
        if self.biometric_current_user:
            user_name = self.biometric_current_user
            avg_pct = int(self.biometric_score_sum / self.biometric_attempts * 100)
            user_str = f"{user_name} {avg_pct}%"
        else:
            user_str = "??? 0%"
        
        # Sliding window scores (format: 0.52 ; 0.48 ; ...)
        window_str = " ; ".join([f"{s:.2f}" for s in self.biometric_scores_window])
        
        # Pad with dashes if window not full
        missing = self.BIOMETRIC_WINDOW_SIZE - len(self.biometric_scores_window)
        if missing > 0:
            padding = " ; ".join(["----"] * missing)
            if window_str:
                window_str = window_str + " ; " + padding
            else:
                window_str = padding
        
        # Top 3 maxes (format: MAX: 0.55 ; 0.53 ; 0.51)
        if self.biometric_window_maxes:
            max_str = "MAX: " + " ; ".join([f"{m:.2f}" for m in self.biometric_window_maxes])
        else:
            max_str = "MAX: ----"
        
        return f"{user_str}: {window_str}  {max_str}"
    
    def get_biometric_summary(self) -> str:
        """
        Get summary of biometric results for this tracker.
        
        Returns:
            Human-readable summary string
        """
        if self.biometric_attempts == 0:
            return "No biometric data"
        
        total_matches = sum(self.biometric_matches.values())
        
        if total_matches == 0:
            return f"UNKNOWN ({self.biometric_attempts} attempts, best={self.biometric_best_score:.2f})"
        
        # Find dominant user
        top_user = max(self.biometric_matches, key=self.biometric_matches.get)
        top_count = self.biometric_matches[top_user]
        match_rate = top_count / self.biometric_attempts * 100
        
        return f"{top_user}: {top_count}/{self.biometric_attempts} ({match_rate:.0f}%), best={self.biometric_best_score:.2f}"
    
    def update_with_detection(self, detection, pts):
        """Update tracker with new detection."""
        self.kalman.update(pts, detection)
        self.last_detection = detection.copy()
        self.last_pts = pts
        self.state = self.TRACKING
        self.frames_without_detection = 0
    
    def update_without_detection(self):
        """Called when no matching detection found."""
        self.frames_without_detection += 1
        
        if self.state == self.TRACKING:
            self.state = self.GRACE_PERIOD
        
        if self.frames_without_detection >= MULTI_FACE_GRACE_FRAMES:
            self.state = self.LOST
    
    def reset_landmark_processor(self):
        """Reset landmark processor (called when tracker is lost)."""
        if self.landmark_processor is not None:
            self.landmark_processor.reset()
    
    def get_prediction_bbox(self, pts):
        """
        Get predicted bbox for matching.
        Returns safe_crop (with margins) for checking if detection is inside.
        """
        if self.kalman.is_ready():
            pred = self.kalman.predict_for_pts(pts)
            if pred is not None:
                return self.kalman.get_safe_crop(pred)
        
        # Cold start - use last detection with large margin
        if self.last_detection:
            x = self.last_detection.get('x_cam', 0)
            y = self.last_detection.get('y_cam', 0)
            w = self.last_detection.get('w_cam', 100)
            h = self.last_detection.get('h_cam', 100)
            margin = 0.5  # 50% margin for cold start
            return {
                'x': max(0, x - int(w * margin)),
                'y': max(0, y - int(h * margin)),
                'w': int(w * (1 + 2 * margin)),
                'h': int(h * (1 + 2 * margin))
            }
        
        return None
    
    def get_crop_bbox(self, pts):
        """Get bbox for cropping (Kalman prediction or raw detection)."""
        if self.kalman.is_ready():
            pred = self.kalman.predict_for_pts(pts)
            if pred is not None:
                return self.kalman.get_safe_crop(pred)
        
        # Cold start - use raw detection with standard margin
        if self.last_detection:
            x = self.last_detection.get('x_cam', 0)
            y = self.last_detection.get('y_cam', 0)
            w = self.last_detection.get('w_cam', 100)
            h = self.last_detection.get('h_cam', 100)
            margin = KALMAN_SAFETY_MARGIN
            return {
                'x': max(0, x - int(w * margin)),
                'y': max(0, y - int(h * margin)),
                'w': min(WIDTH, int(w * (1 + 2 * margin))),
                'h': min(HEIGHT, int(h * (1 + 2 * margin)))
            }
        
        return None
    
    def add_to_buffer(self, image, quality_result, crop_info=None):
        """Add crop to buffer with crop_info for landmark processing."""
        # Set day/night/twilight on first crop
        if self.series_day_night is None and quality_result is not None:
            self.series_day_night = quality_result.get('day_night', 'day')
        
        self.buffer.append({
            'image': image,
            'quality': quality_result,
            'crop_info': crop_info,  # CropInfo for landmark processor
            'timestamp': time.time()
        })
    
    def get_face_area(self):
        """Get face area for priority sorting (larger = higher priority)."""
        if self.last_detection:
            w = self.last_detection.get('w_cam', 0)
            h = self.last_detection.get('h_cam', 0)
            return w * h
        return 0


class MultiFaceManager:
    """
    Manages multiple face trackers with priority-based tracking.
    
    - Tracks up to MAX_TRACKERS faces simultaneously
    - Priority: largest faces (closest to camera)
    - Grace period for temporary detection failures
    - Flush buffers on tracker removal
    """
    
    def __init__(self, save_queue, landmark_processor_config=None, on_tracker_lost_callback=None, on_tracker_created_callback=None):
        self.trackers = {}  # tracker_id -> FaceTracker
        self.next_tracker_id = 1
        self.save_queue = save_queue
        self.lock = Lock()
        self.landmark_processor_config = landmark_processor_config
        self.on_tracker_lost_callback = on_tracker_lost_callback  # Called when tracker is removed
        self.on_tracker_created_callback = on_tracker_created_callback  # Called when tracker is created
        
        # Statistics
        self.total_trackers_created = 0
        self.total_flushes = 0
    
    def _point_in_bbox(self, point, bbox):
        """Check if point (x, y) is inside bbox."""
        if bbox is None:
            return False
        px, py = point
        return (bbox['x'] <= px <= bbox['x'] + bbox['w'] and
                bbox['y'] <= py <= bbox['y'] + bbox['h'])
    
    def _get_detection_center(self, detection):
        """Get center point of detection."""
        x = detection.get('x_cam', 0)
        y = detection.get('y_cam', 0)
        w = detection.get('w_cam', 0)
        h = detection.get('h_cam', 0)
        return (x + w / 2, y + h / 2)
    
    def _get_detection_area(self, detection):
        """Get area of detection for priority sorting."""
        w = detection.get('w_cam', 0)
        h = detection.get('h_cam', 0)
        return w * h
    
    def _distance(self, p1, p2):
        """Euclidean distance between two points."""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def flush_tracker(self, tracker):
        """Flush tracker buffer and queue for saving."""
        # Log biometric summary
        bio_summary = tracker.get_biometric_summary()
        
        if len(tracker.buffer) > 0:
            # Queue flush job
            try:
                self.save_queue.put_nowait({
                    'type': 'flush',
                    'buffer': tracker.buffer.copy(),
                    'tracker_id': tracker.tracker_id,
                    'series_timestamp': tracker.series_timestamp,
                    'series_day_night': tracker.series_day_night or 'day',
                    'series_image_count': tracker.series_image_count,
                    'landmark_processor': tracker.landmark_processor
                })
                self.total_flushes += 1
                print(f"\n[TRACKER-{tracker.tracker_id}] Flush {len(tracker.buffer)} crops | Biometric: {bio_summary}")
            except queue.Full:
                print(f"\n[TRACKER-{tracker.tracker_id}] Flush failed - queue full!")
        else:
            # Even if no crops, log biometric result
            if tracker.biometric_attempts > 0:
                print(f"\n[TRACKER-{tracker.tracker_id}] Lost | Biometric: {bio_summary}")
        
        # Notify pool manager about tracker loss (for queue flush)
        # Pass full tracker so callback can access biometric_current_user and series_day_night
        if self.on_tracker_lost_callback is not None:
            self.on_tracker_lost_callback(tracker)
        
        tracker.buffer.clear()
        tracker.kalman.reset()
        tracker.reset_landmark_processor()  # Reset FaceLandmarkProcessor
    
    def process_detections(self, detections, pts):
        """
        Match detections to trackers and update state.
        
        Args:
            detections: List of face detections from ML model
            pts: Frame PTS
            
        Returns:
            List of active trackers in TRACKING state
        """
        with self.lock:
            # Sort detections by area (largest first for priority)
            sorted_detections = sorted(detections, 
                                       key=lambda d: self._get_detection_area(d), 
                                       reverse=True)
            
            # Step 1: Match detections to existing trackers
            matches = []  # (tracker_id, detection)
            used_detections = set()
            used_trackers = set()
            
            for det in sorted_detections:
                det_center = self._get_detection_center(det)
                best_tracker_id = None
                best_distance = float('inf')
                
                for tid, tracker in self.trackers.items():
                    if tid in used_trackers:
                        continue
                    
                    pred_bbox = tracker.get_prediction_bbox(pts)
                    if pred_bbox is None:
                        continue
                    
                    # Check if detection center is inside prediction bbox
                    if self._point_in_bbox(det_center, pred_bbox):
                        # Calculate distance to prediction center
                        pred_center = (pred_bbox['x'] + pred_bbox['w'] / 2,
                                      pred_bbox['y'] + pred_bbox['h'] / 2)
                        dist = self._distance(det_center, pred_center)
                        
                        if dist < best_distance:
                            best_distance = dist
                            best_tracker_id = tid
                
                if best_tracker_id is not None:
                    matches.append((best_tracker_id, det))
                    used_trackers.add(best_tracker_id)
                    used_detections.add(id(det))
            
            # Step 2: Update matched trackers
            for tracker_id, detection in matches:
                self.trackers[tracker_id].update_with_detection(detection, pts)
            
            # Step 3: Update unmatched trackers (grace period)
            unmatched_tracker_ids = [tid for tid in self.trackers if tid not in used_trackers]
            lost_tracker_ids = []
            
            for tid in unmatched_tracker_ids:
                self.trackers[tid].update_without_detection()
                if self.trackers[tid].state == FaceTracker.LOST:
                    lost_tracker_ids.append(tid)
            
            # Step 4: Flush and remove LOST trackers
            for tid in lost_tracker_ids:
                self.flush_tracker(self.trackers[tid])
                del self.trackers[tid]
                print(f"[TRACKER-{tid}] Removed (lost)")
            
            # Step 5: Create new trackers for unmatched detections
            unmatched_detections = [d for d in sorted_detections if id(d) not in used_detections]
            
            for det in unmatched_detections:
                # Check if we have room for more trackers
                if len(self.trackers) >= MULTI_FACE_MAX_TRACKERS:
                    # Find lowest priority tracker (smallest face)
                    min_area = float('inf')
                    min_tid = None
                    for tid, tracker in self.trackers.items():
                        area = tracker.get_face_area()
                        if area < min_area:
                            min_area = area
                            min_tid = tid
                    
                    # Check if new detection is larger than smallest tracker
                    new_area = self._get_detection_area(det)
                    if new_area > min_area and min_tid is not None:
                        # Flush and remove smallest tracker
                        self.flush_tracker(self.trackers[min_tid])
                        del self.trackers[min_tid]
                        print(f"[TRACKER-{min_tid}] Removed (priority)")
                    else:
                        # New detection is smaller, skip it
                        continue
                
                # Create new tracker
                new_tracker = FaceTracker(self.next_tracker_id, det, pts, 
                                         landmark_processor_config=self.landmark_processor_config)
                self.trackers[self.next_tracker_id] = new_tracker
                self.total_trackers_created += 1
                print(f"\n[TRACKER-{self.next_tracker_id}] Created (area={self._get_detection_area(det):.0f})")
                
                # Notify about new tracker
                if self.on_tracker_created_callback is not None:
                    self.on_tracker_created_callback(self.next_tracker_id)
                
                self.next_tracker_id += 1
            
            # Return active trackers (in TRACKING state only)
            return [t for t in self.trackers.values() if t.state == FaceTracker.TRACKING]
    
    def get_all_trackers(self):
        """Get all trackers (for cropping - only TRACKING state)."""
        with self.lock:
            return [t for t in self.trackers.values() if t.state == FaceTracker.TRACKING]
    
    def flush_all(self):
        """Flush all trackers (for shutdown)."""
        with self.lock:
            for tracker in self.trackers.values():
                self.flush_tracker(tracker)
                # Clear landmark_processor reference to help GC
                if tracker.landmark_processor is not None:
                    tracker.landmark_processor = None
            
            self.trackers.clear()
    
    def flush_all_trackers(self, reason: str = "time-of-day change"):
        """
        Flush all trackers and reset for time-of-day change.
        
        When lighting conditions change (day->night or night->day),
        all trackers are flushed to ensure clean state with new profile.
        
        Args:
            reason: Description for logging
        """
        with self.lock:
            tracker_count = len(self.trackers)
            if tracker_count == 0:
                return
            
            print(f"\n[MULTI-FACE] Flushing all {tracker_count} trackers ({reason})")
            
            for tracker_id, tracker in list(self.trackers.items()):
                self.flush_tracker(tracker)
                # Clear landmark_processor reference
                if tracker.landmark_processor is not None:
                    tracker.landmark_processor = None
                print(f"[TRACKER-{tracker_id}] Removed ({reason})")
            
            self.trackers.clear()
            # Don't reset next_tracker_id - continue incrementing for debugging
    
    def get_stats(self):
        """Get statistics."""
        with self.lock:
            active_count = len([t for t in self.trackers.values() if t.state == FaceTracker.TRACKING])
            grace_count = len([t for t in self.trackers.values() if t.state == FaceTracker.GRACE_PERIOD])
            total_buffered = sum(len(t.buffer) for t in self.trackers.values())
            return {
                'active': active_count,
                'grace': grace_count,
                'total_trackers': len(self.trackers),
                'buffered_crops': total_buffered,
                'total_created': self.total_trackers_created,
                'total_flushes': self.total_flushes
            }


def make_undistort_shader(scale=OPTIMAL_SCALE):
    """
    GLSL shader for GPU-based undistortion using Kannala-Brandt fisheye model.
    
    Applies the SAME transformations as make_distortion_shader (display):
    - Scale (zoom)
    - Lens distortion correction (Kannala-Brandt)
    - Color correction (exposure, gamma, saturation)
    
    This ensures face crops match what is shown on display.
    """
    import math
    bt601_enabled = 1 if BT601_TO_FULL else 0
    
    w = float(WIDTH)
    h = float(HEIGHT)
    half_w = w * 0.5
    half_h = h * 0.5
    half_diag = math.sqrt(half_w * half_w + half_h * half_h)
    
    fov_rad = FOV_DEGREES * math.pi / 180.0
    half_fov = fov_rad * 0.5
    
    f_equidistant = half_diag / half_fov
    f_stereo = half_diag / (2.0 * math.tan(half_fov * 0.5))
    
    cx_px = CENTER_X * w
    cy_px = CENTER_Y * h
    
    return f'''#version 100
#ifdef GL_ES
precision highp float;
#endif

varying vec2 v_texcoord;
uniform sampler2D tex;

const float PI = 3.14159265359;

// Image dimensions
const float img_width = {w};
const float img_height = {h};

// Projection parameters
const float half_diag = {half_diag};
const float half_fov = {half_fov};
const float f_equidistant = {f_equidistant};
const float f_stereo = {f_stereo};

// Center in pixels
const float cx_px = {cx_px};
const float cy_px = {cy_px};

// Kannala-Brandt coefficients
const float k1 = {K1};
const float k2 = {K2};
const float k3 = {K3};
const float k4 = {K4};

// Scale (same as display shader)
const float scale = {scale};

// Color correction (same as display shader)
const float saturation = {SATURATION};
const float exposure = {EXPOSURE};
const float brightness = {BRIGHTNESS};
const float contrast = {CONTRAST};
const float gamma_val = {GAMMA};
const int bt601Enabled = {bt601_enabled};

vec3 adjustColors(vec3 color) {{
    if (bt601Enabled == 1) {{
        color = (color - 0.0627) * 1.164;
    }}
    color = color * exposure;
    if (contrast != 1.0) {{
        color = (color - 0.18) * contrast + 0.18;
    }}
    color = color * brightness;
    if (gamma_val != 1.0) {{
        color = pow(max(color, vec3(0.0)), vec3(1.0 / gamma_val));
    }}
    float gray = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(vec3(gray), color, saturation);
    return clamp(color, 0.0, 1.0);
}}

void main() {{
    vec2 uv = v_texcoord;
    
    // Apply scale (same as display shader)
    uv = (uv - 0.5) / scale + 0.5;
    
    // Convert UV to pixels
    float px_x = uv.x * img_width;
    float px_y = uv.y * img_height;
    
    // Position relative to projection center
    float pos_x = px_x - cx_px;
    float pos_y = px_y - cy_px;
    
    // Output radius in stereographic space
    float r_out = sqrt(pos_x * pos_x + pos_y * pos_y);
    
    // Center pixel - no transformation needed
    if (r_out < 0.5) {{
        vec4 color = texture2D(tex, v_texcoord);
        color.rgb = adjustColors(color.rgb);
        gl_FragColor = color;
        return;
    }}
    
    // STEP 1: Inverse stereographic projection -> angle θ
    float theta = 2.0 * atan(r_out / (2.0 * f_stereo));
    
    // STEP 2: Kannala-Brandt distortion
    float theta2 = theta * theta;
    float theta4 = theta2 * theta2;
    float theta6 = theta4 * theta2;
    float theta8 = theta4 * theta4;
    float theta_d = theta * (1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8);
    
    // STEP 3: Equidistant mapping to source radius
    float r_src = f_equidistant * theta_d;
    
    // STEP 4: Calculate source coordinates
    float ratio = r_src / r_out;
    float src_x = pos_x * ratio + cx_px;
    float src_y = pos_y * ratio + cy_px;
    
    // Convert to UV
    vec2 src_uv = vec2(src_x / img_width, src_y / img_height);
    
    // Bounds check - black if outside source image (same as display)
    if (src_uv.x < 0.0 || src_uv.x > 1.0 || src_uv.y < 0.0 || src_uv.y > 1.0) {{
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }}
    
    vec4 color = texture2D(tex, src_uv);
    color.rgb = adjustColors(color.rgb);
    gl_FragColor = color;
}}'''


# ============================================================================
# DISPLAY DETECTOR (Headless Mode Support)
# ============================================================================

class DisplayDetector:
    """
    Detects the presence of an HDMI display on the Qualcomm QCS6490.

    Method: Parsing dmesg for LT9611 HDMI bridge logs.
    LT9611UXC logs every HDMI hot-plug state change.

    Note: On this system, DRM sysfs (/sys/class/drm/card0-DP-1/status)
    does not reflect the real HDMI state - it always shows "disconnected".
    That's why we use dmesg logs from the LT9611 driver.

    Detection strategy (option C):
    - DISPLAY mode: do NOT monitor LT9611, detect EGL/DRM errors in bus_handler
    - HEADLESS mode: Monitor LT9611, a single 'connected' reading -> restart to DISPLAY
    - check_lt9611_connected() as a "last resort" on EGL/DRM errors
    """
    
    def __init__(self):
        self._last_known_state = None
        self._state_change_callback = None
        self._monitor_thread = None
        self._stop_monitor = Event()
        self._lt9611_warning_shown = False  # Track if "no logs found" warning was shown
        
        # Initial state detection
        self._last_known_state = self.check_lt9611_connected()
        state_str = "CONNECTED" if self._last_known_state else "DISCONNECTED"
        print(f"[DISPLAY] Initial state: HDMI {state_str}")
    
    def check_lt9611_connected(self) -> bool:
        """
        Checks whether the HDMI display is connected according to LT9611 logs.

        Public method - used for:
        - Initialization (start mode detection)
        - As a "last resort" on EGL/DRM errors
        - In HEADLESS mode to detect a monitor connection

        Returns:
            True if LT9611 logs 'connected', False otherwise
        """
        try:
            result = subprocess.run(
                ['dmesg'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            # Look for all lines with the LT9611 status
            # Format: "lt9611uxc 0-002b: [name=HDMI-A-1]:[status=connected]"
            pattern = r'lt9611uxc.*\[status=(connected|disconnected)\]'
            matches = re.findall(pattern, result.stdout)
            
            if matches:
                # The last status determines the current state
                self._lt9611_warning_shown = False  # Reset warning flag
                last_status = matches[-1]
                is_connected = (last_status == 'connected')
                return is_connected
            else:
                # No LT9611 logs
                if not self._lt9611_warning_shown:
                    print("[DISPLAY] LT9611 check: no logs found in dmesg")
                    self._lt9611_warning_shown = True
                return False
                
        except subprocess.TimeoutExpired:
            print("[DISPLAY] LT9611 check: timeout reading dmesg")
            return self._last_known_state if self._last_known_state is not None else False
        except Exception as e:
            print(f"[DISPLAY] LT9611 check error: {e}")
            return self._last_known_state if self._last_known_state is not None else False
    
    def get_last_known_state(self) -> bool:
        """Returns the last known state (without checking again)."""
        return self._last_known_state if self._last_known_state is not None else False
    
    def start_monitor_headless(self, callback, interval_sec: int = 5):
        """
        Starts a thread monitoring display state changes.

        ONLY for HEADLESS mode - looks for a monitor being connected.
        In DISPLAY mode the monitor is NOT started (we use EGL/DRM errors).
        """
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            print("[DISPLAY] Monitor already running")
            return
        
        self._state_change_callback = callback
        self._stop_monitor.clear()
        
        self._monitor_thread = Thread(
            target=self._monitor_loop_headless,
            args=(interval_sec,),
            daemon=True
        )
        self._monitor_thread.start()
        print(f"[DISPLAY] HEADLESS monitor started (checking LT9611 every {interval_sec}s for connection)")
    
    def stop_monitor(self):
        """Stops the monitoring thread."""
        self._stop_monitor.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None
            print("[DISPLAY] Monitor stopped")
    
    def _monitor_loop_headless(self, interval_sec: int):
        """
        Monitoring loop for HEADLESS mode.

        Looks for a monitor being connected (status=connected).
        A single positive reading -> callback -> restart to DISPLAY.
        """
        while not self._stop_monitor.is_set():
            if self._stop_monitor.wait(timeout=interval_sec):
                break
            
            # Check whether a monitor appeared
            is_connected = self.check_lt9611_connected()

            if is_connected and not self._last_known_state:
                # A monitor appeared!
                print(f"[DISPLAY] HEADLESS: Monitor connected detected!")
                self._last_known_state = True
                if self._state_change_callback:
                    try:
                        self._state_change_callback(True)  # True = connected
                    except Exception as e:
                        print(f"[DISPLAY] Callback error: {e}")


# ============================================================================
# AIR GAP PIPELINE
# ============================================================================

Gst.init(None)

class AirGapPipeline:
    """
    Three isolated pipelines with physical memory isolation.
    
    Pipeline A: RTSP -> Display (split-view with bbox) + H.264 distribution
    Pipeline B: H.264 -> Decode -> ML Inference -> Kalman update
    Pipeline C: H.264 -> Decode -> GPU Crop+Undistort -> Face Save
    
    Python bridge distributes H.264 packets to B and C, forcing
    independent DMABUF allocation in each pipeline's DRM context.
    """
    
    def __init__(self):
        # === 3 ISOLATED PIPELINES ===
        self.pipeline_a = None  # Display only (split-view) + H.264 output
        self.pipeline_b = None  # ML inference only
        self.pipeline_c = None  # Face Crop (GPU crop + undistort)
        
        # Key elements
        self.h264_src_b = None   # appsrc in Pipeline B (ML)
        self.h264_src_c = None   # appsrc in Pipeline C (Face Crop)
        self.shader_orig = None  # passthrough shader (left view)
        self.shader_corr = None  # distortion correction shader (right view)
        self.shader_undistort = None  # undistortion shader (Pipeline C)
        self.overlay_info = None # textoverlay for OSD
        
        # Main loop
        self.loop = None
        self.stop_event = Event()
        self.shutdown_in_progress = False
        self.start_time = None
        
        # FPS counters
        self.fps_display = FPSCounter("display")
        self.fps_h264_bridge = FPSCounter("bridge")
        self.fps_inference = FPSCounter("inference")
        self.fps_crop = FPSCounter("crop")
        
        # Performance
        self.perf_monitor = PerformanceMonitor()
        
        # Face save queue (must be created before MultiFaceManager)
        self.face_save_queue = queue.Queue(maxsize=10)
        self.face_save_thread = None
        
        # Multi-face tracking manager (with landmark processor config)
        self.multi_face_manager = MultiFaceManager(
            self.face_save_queue,
            landmark_processor_config=LANDMARK_PROCESSOR_CONFIG if HRNET_ENABLED else None,
            on_tracker_lost_callback=self._on_tracker_lost,
            on_tracker_created_callback=self._on_tracker_created
        )
        
        # Face crop manager (for folder management and stats)
        self.face_crop_manager = FaceCropManager()
        
        # Initialize sun time classifier for day/night/twilight classification
        self.sun_time_classifier = SunTimeClassifier(
            latitude=SUN_TIME_LATITUDE,
            longitude=SUN_TIME_LONGITUDE,
            twilight_minutes=SUN_TIME_TWILIGHT_MINUTES,
            utc_offset=SUN_TIME_UTC_OFFSET
        )
        
        # Face quality analyzer with sun time classifier
        if FACE_QUALITY_ENABLED:
            self.quality_analyzer = FaceQualityAnalyzer(self.sun_time_classifier)
            print(f"[QUALITY] Using sun-time based day/night classification")
        else:
            self.quality_analyzer = None
        
        # NOTE: CalibrationCaptureManager removed - functionality merged into BiometricPoolManager
        
        # HRNet landmark inference (Step 5)
        self.hrnet = None
        if HRNET_ENABLED:
            self.hrnet = HRNetInference(
                wrapper_path=HRNET_WRAPPER_PATH,
                model_path=HRNET_MODEL_PATH,
                config=HRNET_INFERENCE_CONFIG
            )
            print(f"[HRNET] Inference module initialized")
        
        # ArcFace biometric inference
        self.arcface = None
        self.anchor_manager = None      # Legacy - kept for fallback
        self.biometric_matcher = None   # Legacy - kept for fallback
        self.pool_manager = None        # New BiometricPoolManager
        self.pool_integrity = None      # Pool Integrity Manager (checksums, backup)
        self.arcface_infer_count = 0
        
        # Door Access Controller (backlight + door signal)
        self.door_controller = None
        
        # SwitchBot Lock Ultra Controller
        self.switchbot_controller = None
        
        if ARCFACE_BIOMETRIC_ENABLED:
            self.arcface = ArcFaceInference(
                wrapper_path=ARCFACE_BIOMETRIC_WRAPPER_PATH,
                model_path=ARCFACE_BIOMETRIC_MODEL_PATH,
                config=ARCFACE_BIOMETRIC_CONFIG
            )
            print(f"[ARCFACE] Inference module initialized")
        
        # Face detection state
        self.face_lock = Lock()
        self.face_count = 0
        self.faces = []
        self.inference_count = 0
        self.tensor_info_logged = False
        
        # Time-of-day tracking for profile switching
        self.last_time_of_day = None  # Will be set on first crop
        
        # Detection statistics
        self.detection_timestamps = []  # For rolling average det/s
        
        # Debug
        self.face_debug_buffer = []
        self.face_debug_batch_size = 10
        
        # H.264 caps (will be set from first buffer)
        self.h264_caps = None
        self.h264_caps_set_b = False
        self.h264_caps_set_c = False
        
        # === ASYNC QUEUES (Producer-Consumer pattern) ===
        
        # H.264 distribution queue (feeds Pipeline B and C)
        self.bridge_queue = queue.Queue(maxsize=30)
        self.bridge_worker_thread = None
        
        # Error tracking
        self.pipeline_a_error = None
        self.pipeline_b_error = None
        self.pipeline_c_error = None
        
        # === HEADLESS MODE SUPPORT ===
        # Display detection
        self.display_detector = DisplayDetector()
        self.headless_mode = not self.display_detector.get_last_known_state()
        
        if self.headless_mode:
            print("[MODE] Running in HEADLESS mode (no HDMI display)")
        else:
            print("[MODE] Running in DISPLAY mode (HDMI connected)")
        
        # Flag for display change restart
        self.restart_requested = False
        
        # Flag for RTSP error restart (connection lost, EOS from Pipeline A)
        self.rtsp_error_restart = False
        
        # === EGL/DRM ERROR DETECTION (for DISPLAY mode only) ===
        # Detects display disconnection via EGL/DRM errors instead of polling LT9611 logs
        self._egl_error_count = 0
        self._egl_error_threshold = 3  # Require 3 consecutive fatal errors before disconnect
        self._egl_error_timeout = 30.0  # Reset counter if no error for 30s
        self._last_egl_error_time = 0.0
        self._last_successful_frame_time = time.time()
        
        # Patterns indicating real display disconnection (fatal - trigger debounce)
        self._egl_fatal_patterns = [
            'egl display connection failed',
            'could not open display',
            'drm device not found',
            'no egl configs found',
            'failed to create egl context',
            'eglinitialize failed',
            'drmmodeset crtc failed',
            'failed to set mode',
            'no connector found',
            'display connection lost',
        ]
        
        # Patterns to ignore (transient errors - don't trigger debounce)
        self._egl_transient_patterns = [
            'could not render frame',
            'buffer allocation failed',
            'page flip timed out',
            'gbm',  # Already filtered but just in case
            'eglformatqualifier',
        ]
    
    def _set_shader_bbox(self, shader, x, y, w, h, visible=True):
        """Set bbox uniforms on a glshader element."""
        if not shader:
            return
        try:
            uniforms = f'''
                bbox_x={x:.6f}
                bbox_y={y:.6f}
                bbox_w={w:.6f}
                bbox_h={h:.6f}
                bbox_visible={1.0 if visible else 0.0}
            '''
            shader.set_property('uniforms', uniforms)
        except Exception as e:
            pass  # Silently ignore - shader may not be ready
    
    def update_bbox_display(self):
        """Update bbox on shaders from latest face detection."""
        if self.stop_event.is_set():
            return False
        
        with self.face_lock:
            faces = self.faces.copy()
        
        if faces:
            # Use first (highest confidence) face
            face = faces[0]
            
            # Convert camera coords to normalized UV (0-1)
            # For passthrough shader (original view) - full frame
            x_orig = face['x_cam'] / WIDTH
            y_orig = face['y_cam'] / HEIGHT
            w_orig = face['w_cam'] / WIDTH
            h_orig = face['h_cam'] / HEIGHT
            
            # For corrected shader - need to account for crop
            # The bbox coords are already in camera space, need to map to cropped space
            # Crop takes HW_CROP_X to HW_CROP_X + HW_CROP_W from original
            x_in_crop = (face['x_cam'] - HW_CROP_X) / HW_CROP_W
            y_in_crop = face['y_cam'] / HEIGHT
            w_in_crop = face['w_cam'] / HW_CROP_W
            h_in_crop = face['h_cam'] / HEIGHT
            
            # Update shaders
            if self.shader_orig:
                self._set_shader_bbox(self.shader_orig, x_orig, y_orig, w_orig, h_orig, visible=True)
            
            if self.shader_corr:
                # Only show if bbox is within cropped region
                if x_in_crop >= 0 and x_in_crop + w_in_crop <= 1.0:
                    self._set_shader_bbox(self.shader_corr, x_in_crop, y_in_crop, w_in_crop, h_in_crop, visible=True)
                else:
                    self._set_shader_bbox(self.shader_corr, 0, 0, 0, 0, visible=False)
        else:
            # No faces - hide bbox
            if self.shader_orig:
                self._set_shader_bbox(self.shader_orig, 0, 0, 0, 0, visible=False)
            if self.shader_corr:
                self._set_shader_bbox(self.shader_corr, 0, 0, 0, 0, visible=False)
        
        return True  # Continue timer
    
    def build_pipeline_a(self):
        """
        Build Pipeline A: RTSP -> Display + H.264 output
        
        Structure:
        rtspsrc -> rtph264depay -> h264parse -> tee
            |-> queue -> v4l2h264dec -> glupload -> display (split-view)
            |-> queue -> appsink (h264_sink) for distribution to B and C
        
        NO map() operations here = no GBM conflicts = 25 FPS
        This pipeline only handles display - ML and Face Crop are in B and C.
        
        Latency budget (~950ms total):
            rtspsrc latency     = 400ms
            decode_queue (3×40) = 120ms
            multiqueue          = 200ms (max)
            glvideomixer        = 100ms (required for graceful shutdown sync)
            queue (2×40)        =  80ms
            decoder internal    =  ~50ms
        
        NOTE: glvideomixer latency must be >= 100ms for stable shutdown.
        Setting it to 0 causes race conditions during pipeline teardown.
        """
        half_w = HALF_WIDTH
        half_h = HALF_HEIGHT
        output_width = WIDTH
        output_height = half_h
        
        # Build RTSP connection string with stability parameters
        do_retransmission_str = "true" if RTSP_DO_RETRANSMISSION else "false"
        
        pipeline_str = f'''
            rtspsrc name=src location="{RTSP_URL}" latency={LATENCY} protocols={RTSP_PROTOCOLS}
                buffer-mode=slave timeout={RTSP_TIMEOUT_US} tcp-timeout={RTSP_TCP_TIMEOUT_US}
                connection-speed=10000 retry={RTSP_RETRY} do-retransmission={do_retransmission_str}
            ! rtph264depay ! h264parse name=parser config-interval=-1 
            ! tee name=h264_tee
            
            h264_tee. ! queue name=decode_queue max-size-buffers=3 max-size-time=120000000 leaky=no
            ! v4l2h264dec name=decoder_display
            ! video/x-raw,format=NV12,width={WIDTH},height={HEIGHT}
            ! glupload name=upload
            ! tee name=gl_tee
            
            glvideomixer name=mixer background=black latency=100000000 start-time-selection=first
                sink_0::xpos=0 sink_0::ypos=0
                sink_1::xpos={half_w} sink_1::ypos=0
            ! video/x-raw(memory:GLMemory),width={output_width},height={output_height},format=RGBA
            ! gldownload ! video/x-raw,format=RGBA
            ! textoverlay name=overlay_info text="3-PIPELINE - Initializing..." valignment=top halignment=left
              font-desc="Sans Bold 9" shaded-background=true xpad=10 ypad=5
            ! glupload
            ! queue max-size-buffers=2 max-size-time=80000000 leaky=no
            ! glimagesink sync=true qos=false name=sink
            
            multiqueue name=mq max-size-buffers=5 max-size-time=200000000 sync-by-running-time=true
            
            gl_tee. ! mq.sink_0
            mq.src_0 ! glcolorconvert ! glshader name=shader_orig ! glcolorscale name=scale_left
            ! video/x-raw(memory:GLMemory),width={half_w},height={half_h},format=RGBA
            ! mixer.sink_0

            gl_tee. ! mq.sink_1
            mq.src_1 ! glcolorconvert ! glshader name=shader_corr ! glcolorscale name=scale_right
            ! video/x-raw(memory:GLMemory),width={half_w},height={half_h},format=RGBA
            ! mixer.sink_1
            
            h264_tee. ! queue name=h264_queue max-size-buffers=3 max-size-time=120000000 leaky=downstream
            ! appsink name=h264_sink emit-signals=true max-buffers=1 drop=true sync=false
        '''
        
        print("[PIPELINE-A] Building Display + H.264 output (distributes to B and C)...")
        
        try:
            self.pipeline_a = Gst.parse_launch(pipeline_str)
        except Exception as e:
            print(f"[ERROR] Pipeline A parse failed: {e}")
            return False
        
        # Setup shaders with bbox uniforms
        self.shader_orig = self.pipeline_a.get_by_name('shader_orig')
        if self.shader_orig:
            self.shader_orig.set_property('fragment', make_passthrough_shader())
            # Initialize bbox uniforms (hidden by default)
            self._set_shader_bbox(self.shader_orig, 0, 0, 0, 0, visible=False)
        
        self.shader_corr = self.pipeline_a.get_by_name('shader_corr')
        if self.shader_corr:
            self.shader_corr.set_property('fragment', make_distortion_shader(
                scale=OPTIMAL_SCALE,
                crop_left_uv=CROP_LEFT_UV,
                crop_width_uv=CROP_WIDTH_UV,
                pillar_left=PILLAR_LEFT,
                pillar_right=PILLAR_RIGHT,
                pillar_content_width=PILLAR_WIDTH
            ))
            # Initialize bbox uniforms (hidden by default)
            self._set_shader_bbox(self.shader_corr, 0, 0, 0, 0, visible=False)
        
        # Get textoverlay for OSD
        self.overlay_info = self.pipeline_a.get_by_name('overlay_info')
        
        # Connect H.264 sink (bridge to Pipeline B)
        h264_sink = self.pipeline_a.get_by_name('h264_sink')
        if h264_sink:
            h264_sink.set_property('caps', Gst.Caps.from_string(
                'video/x-h264,stream-format=byte-stream,alignment=au'
            ))
            h264_sink.connect('new-sample', self._on_h264_sample)
        
        # FPS probe on display
        upload = self.pipeline_a.get_by_name('upload')
        if upload:
            pad = upload.get_static_pad('src')
            if pad:
                pad.add_probe(Gst.PadProbeType.BUFFER, self._on_display_frame)
        
        print("[PIPELINE-A] OK - Display + H.264 bridge (HQ moved to Pipeline B)")
        return True
    
    def build_pipeline_a_headless(self):
        """
        Build Pipeline A for HEADLESS mode: RTSP -> H.264 output only (no display).
        
        Structure:
        rtspsrc -> rtph264depay -> h264parse -> tee
            |-> fakesink (replaces display branch)
            |-> appsink (h264_sink) for distribution to B and C
        
        This pipeline has minimal GPU usage - no decode, no GL, no display.
        All processing happens in Pipeline B (ML) and Pipeline C (Face Crop).
        """
        # Build RTSP connection string with stability parameters
        do_retransmission_str = "true" if RTSP_DO_RETRANSMISSION else "false"
        
        pipeline_str = f'''
            rtspsrc name=src location="{RTSP_URL}" latency={LATENCY} protocols={RTSP_PROTOCOLS}
                buffer-mode=slave timeout={RTSP_TIMEOUT_US} tcp-timeout={RTSP_TCP_TIMEOUT_US}
                connection-speed=10000 retry={RTSP_RETRY} do-retransmission={do_retransmission_str}
            ! rtph264depay ! h264parse name=parser config-interval=-1 
            ! tee name=h264_tee
            
            h264_tee. ! queue name=fake_queue max-size-buffers=1 leaky=downstream
            ! fakesink sync=false async=false
            
            h264_tee. ! queue name=h264_queue max-size-buffers=3 max-size-time=120000000 leaky=downstream
            ! appsink name=h264_sink emit-signals=true max-buffers=1 drop=true sync=false
        '''
        
        print("[PIPELINE-A] Building HEADLESS mode (no display, H.264 only)...")
        
        try:
            self.pipeline_a = Gst.parse_launch(pipeline_str)
        except Exception as e:
            print(f"[ERROR] Pipeline A (headless) parse failed: {e}")
            return False
        
        # No shaders or overlay in headless mode
        self.shader_orig = None
        self.shader_corr = None
        self.overlay_info = None
        
        # Connect H.264 sink (bridge to Pipeline B and C)
        h264_sink = self.pipeline_a.get_by_name('h264_sink')
        if h264_sink:
            h264_sink.set_property('caps', Gst.Caps.from_string(
                'video/x-h264,stream-format=byte-stream,alignment=au'
            ))
            h264_sink.connect('new-sample', self._on_h264_sample)
        
        print("[PIPELINE-A] OK - Headless mode (no display)")
        return True
    
    def build_pipeline_b(self):
        """
        Build Pipeline B: H.264 input -> Decode -> ML Inference ONLY
        
        Completely isolated from Pipeline A - separate DRM/DMABUF context.
        This pipeline ONLY does ML inference - Face Crop is in Pipeline C.
        
        Structure:
        appsrc(H.264) -> decode -> qtivtransform (crop) -> ML -> tensor_sink
        """
        hw_crop_str = f'"<{HW_CROP_X}, {HW_CROP_Y}, {HW_CROP_W}, {HW_CROP_H}>"'
        
        pipeline_str = f'''
            appsrc name=h264_src format=time is-live=true do-timestamp=false
            ! h264parse
            ! v4l2h264dec name=decoder_ml capture-io-mode=dmabuf
            ! video/x-raw,format=NV12,width={WIDTH},height={HEIGHT}
            ! qtivtransform name=ml_crop crop={hw_crop_str}
            ! video/x-raw,format=NV12,width={MODEL_INPUT_WIDTH},height={MODEL_INPUT_HEIGHT}
            ! qtimlvconverter
            ! qtimltflite name=detector model={MODEL_PATH} delegate=external 
              external-delegate-path={QNN_DELEGATE_PATH}
              external-delegate-options="QNNExternalDelegate,backend_type=htp;"
            ! appsink name=tensor_sink emit-signals=true max-buffers=1 drop=true sync=false
        '''
        
        print(f"[PIPELINE-B] Building ML Inference ONLY (isolated DMABUF)...")
        print(f"[PIPELINE-B] Crop: {hw_crop_str}")
        print(f"[PIPELINE-B] Delegate: {QNN_DELEGATE_PATH}")
        print(f"[PIPELINE-B] Options: backend_type=htp")
        
        try:
            self.pipeline_b = Gst.parse_launch(pipeline_str)
        except Exception as e:
            print(f"[ERROR] Pipeline B parse failed: {e}")
            return False
        
        # Get appsrc for H.264 bridge
        self.h264_src_b = self.pipeline_b.get_by_name('h264_src')
        if not self.h264_src_b:
            print("[ERROR] Failed to get h264_src for Pipeline B")
            return False
        
        # Connect tensor sink (ML inference results)
        tensor_sink = self.pipeline_b.get_by_name('tensor_sink')
        if tensor_sink:
            tensor_sink.connect('new-sample', self._on_tensor_sample)
        
        print("[PIPELINE-B] OK - Isolated ML inference")
        return True
    
    def build_pipeline_c(self):
        """
        Build Pipeline C: GPU Undistortion + Python Crop
        
        Completely isolated from Pipeline A and B - separate DRM/DMABUF context.
        Uses glshader for GPU-based undistortion only.
        Crop is done in Python to preserve original face proportions.
        
        Structure:
        appsrc(H.264) -> decode -> glupload -> glshader(undistort) -> gldownload -> appsink
        """
        pipeline_str = f'''
            appsrc name=h264_src format=time is-live=true do-timestamp=false
            ! h264parse
            ! v4l2h264dec name=decoder_hq capture-io-mode=dmabuf
            ! video/x-raw,format=NV12,width={WIDTH},height={HEIGHT}
            ! glupload
            ! glcolorconvert
            ! glshader name=shader_undistort
            ! gldownload
            ! video/x-raw,format=RGBA,width={WIDTH},height={HEIGHT}
            ! appsink name=crop_sink emit-signals=true max-buffers=2 drop=true sync=false
        '''
        
        print(f"[PIPELINE-C] Building GPU Undistort + Python Crop ({WIDTH}x{HEIGHT})...")
        
        try:
            self.pipeline_c = Gst.parse_launch(pipeline_str)
        except Exception as e:
            print(f"[ERROR] Pipeline C parse failed: {e}")
            return False
        
        # Get appsrc for H.264 bridge
        self.h264_src_c = self.pipeline_c.get_by_name('h264_src')
        if not self.h264_src_c:
            print("[ERROR] Failed to get h264_src for Pipeline C")
            return False
        
        # Setup undistort shader
        self.shader_undistort = self.pipeline_c.get_by_name('shader_undistort')
        if self.shader_undistort:
            self.shader_undistort.set_property('fragment', make_undistort_shader())
            print("[PIPELINE-C] Undistort shader initialized")
        
        # Connect crop sink
        crop_sink = self.pipeline_c.get_by_name('crop_sink')
        if crop_sink:
            crop_sink.connect('new-sample', self._on_crop_sample)
        
        print("[PIPELINE-C] OK - GPU Undistort + Python Crop pipeline")
        return True
    
    def _on_display_frame(self, pad, info):
        """FPS counter for display."""
        self.fps_display.tick()
        
        # Reset EGL error counter periodically when frames are flowing
        # This confirms display is working - throttle to once per second
        if not self.headless_mode:
            now = time.time()
            if now - self._last_successful_frame_time > 1.0:
                if self._egl_error_count > 0:
                    print(f"[EGL-DRM] Frames flowing - resetting error counter (was {self._egl_error_count})")
                    self._egl_error_count = 0
                self._last_successful_frame_time = now
        
        return Gst.PadProbeReturn.OK
    
    def _on_crop_sample(self, sink):
        """
        Pipeline C: Receive undistorted frames and crop faces for all active trackers.
        
        For each tracker in TRACKING state:
        - Get crop bbox from Kalman prediction
        - Extract face region from frame
        - Analyze quality
        - Add to tracker's buffer
        - Queue for saving when buffer is full
        """
        if self.stop_event.is_set():
            return Gst.FlowReturn.EOS
        
        sample = sink.emit('pull-sample')
        if not sample:
            return Gst.FlowReturn.OK
        
        buffer = sample.get_buffer()
        if not buffer:
            return Gst.FlowReturn.OK
        
        frame_pts = buffer.pts
        
        # === Time-of-day monitoring (for profile switching) ===
        # Get current time classification from sun position
        current_time_of_day = 'day'  # Default
        if self.sun_time_classifier is not None:
            sun_result = self.sun_time_classifier.classify()
            current_time_of_day = sun_result['classification'].lower()  # 'day', 'night', 'twilight'
        
        # Check for time-of-day change
        if self.last_time_of_day is not None and self.last_time_of_day != current_time_of_day:
            print(f"\n[TIME-CHANGE] {self.last_time_of_day.upper()} -> {current_time_of_day.upper()}")
            # Flush all trackers to ensure clean state with new profile
            self.multi_face_manager.flush_all_trackers(f"{self.last_time_of_day} -> {current_time_of_day}")
        
        self.last_time_of_day = current_time_of_day
        
        # Get active trackers
        active_trackers = self.multi_face_manager.get_all_trackers()
        if not active_trackers:
            return Gst.FlowReturn.OK
        
        # Map RGBA data (full frame 1920x1080) - once for all trackers
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK
        
        try:
            # Convert to numpy array (RGBA full frame)
            rgba_data = np.frombuffer(map_info.data, dtype=np.uint8).reshape((HEIGHT, WIDTH, 4))
            
            # Process each active tracker
            for tracker in active_trackers:
                # Get crop bbox for this tracker
                crop_bbox = tracker.get_crop_bbox(frame_pts)
                if crop_bbox is None:
                    continue
                
                # Get crop coordinates
                x = max(0, crop_bbox.get('x', 0))
                y = max(0, crop_bbox.get('y', 0))
                w = crop_bbox.get('w', 100)
                h = crop_bbox.get('h', 100)
                
                # Clamp to frame boundaries
                x2 = min(WIDTH, x + w)
                y2 = min(HEIGHT, y + h)
                x = max(0, x)
                y = max(0, y)
                
                crop_w = x2 - x
                crop_h = y2 - y
                
                # Skip if crop is too large or too small
                if crop_w > FACE_CROP_MAX_SIZE or crop_h > FACE_CROP_MAX_SIZE:
                    continue
                if crop_w < 20 or crop_h < 20:
                    continue
                
                # Crop from undistorted frame (numpy slice is fast)
                face_crop = rgba_data[y:y2, x:x2].copy()
                
                # Convert RGBA to RGB
                rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_RGBA2RGB)
                
                # Analyze quality
                quality_result = None
                if self.quality_analyzer is not None:
                    quality_result = self.quality_analyzer.analyze(rgb_crop)
                
                self.fps_crop.tick()
                
                # Create CropInfo for landmark processor
                # Calculate padding info for square padding before HRNet
                padded_size = max(crop_w, crop_h)
                pad_x = (padded_size - crop_w) // 2
                pad_y = (padded_size - crop_h) // 2
                
                crop_info = CropInfo(
                    x=x, y=y, 
                    width=crop_w, height=crop_h,
                    timestamp=frame_pts,
                    time_of_day=current_time_of_day,
                    pad_x=pad_x, pad_y=pad_y,
                    padded_size=padded_size
                )
                
                # Add to tracker's buffer
                tracker.add_to_buffer(rgb_crop, quality_result, crop_info=crop_info)
                self.face_crop_manager.total_crops += 1
                
                # Check if tracker's buffer is full
                if len(tracker.buffer) >= FACE_CROP_BATCH_SIZE:
                    # Queue batch for saving
                    try:
                        self.face_save_queue.put_nowait({
                            'type': 'batch',
                            'buffer': tracker.buffer.copy(),
                            'tracker_id': tracker.tracker_id,
                            'series_timestamp': tracker.series_timestamp,
                            'series_day_night': tracker.series_day_night or 'day',
                            'series_image_count': tracker.series_image_count,
                            'landmark_processor': tracker.landmark_processor
                        })
                        # Update image count and clear buffer
                        tracker.series_image_count += len(tracker.buffer)
                        tracker.buffer.clear()
                    except queue.Full:
                        pass
        
        finally:
            buffer.unmap(map_info)
        
        return Gst.FlowReturn.OK
    
    def _on_h264_sample(self, sink):
        """
        H.264 Bridge PRODUCER: Quickly queue H.264 packets for distribution.
        This callback must be FAST - only extracts data and queues it.
        Actual push to Pipeline B and C happens in bridge_worker thread.
        """
        if self.stop_event.is_set():
            return Gst.FlowReturn.EOS
        
        sample = sink.emit('pull-sample')
        if not sample:
            return Gst.FlowReturn.OK
        
        buffer = sample.get_buffer()
        if not buffer:
            return Gst.FlowReturn.OK
        
        # Get caps on first buffer
        caps = None
        if not self.h264_caps_set_b or not self.h264_caps_set_c:
            caps = sample.get_caps()
            self.h264_caps = caps  # Store for later use
        
        # Map and copy buffer data (fast operation)
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK
        
        try:
            # Extract data and timestamps (deep copy)
            data = bytes(map_info.data)
            pts = buffer.pts
            dts = buffer.dts
            duration = buffer.duration
            
            # Queue item: (data, pts, dts, duration, caps)
            item = (data, pts, dts, duration, caps)
            
            # Non-blocking put - drop frame if queue full
            try:
                self.bridge_queue.put_nowait(item)
            except queue.Full:
                pass  # Drop frame, don't block Pipeline A
        
        finally:
            buffer.unmap(map_info)
        
        return Gst.FlowReturn.OK
    
    def bridge_worker(self):
        """
        H.264 Bridge CONSUMER: Distribute H.264 packets to Pipeline B and C.
        
        Both pipelines receive the same H.264 stream but decode independently
        in isolated DMABUF contexts. This eliminates GBM conflicts.
        """
        print("[BRIDGE] Worker thread started (distributing to B and C)")
        
        while not self.stop_event.is_set():
            try:
                # Block with timeout to allow checking stop_event
                item = self.bridge_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            if item is None:  # Poison pill for shutdown
                break
            
            data, pts, dts, duration, caps = item
            
            # Set caps on Pipeline B (first buffer)
            if caps and not self.h264_caps_set_b and self.h264_src_b:
                self.h264_src_b.set_property('caps', caps)
                self.h264_caps_set_b = True
                print(f"[BRIDGE] Pipeline B caps set: {caps.to_string()}")
            
            # Set caps on Pipeline C (first buffer)
            if caps and not self.h264_caps_set_c and self.h264_src_c:
                self.h264_src_c.set_property('caps', caps)
                self.h264_caps_set_c = True
                print(f"[BRIDGE] Pipeline C caps set")
            
            # Push to Pipeline B (ML Inference)
            if self.h264_src_b:
                try:
                    buffer_b = Gst.Buffer.new_allocate(None, len(data), None)
                    buffer_b.fill(0, data)
                    buffer_b.pts = pts
                    buffer_b.dts = dts
                    buffer_b.duration = duration
                    
                    ret = self.h264_src_b.emit('push-buffer', buffer_b)
                    if ret == Gst.FlowReturn.OK:
                        self.fps_h264_bridge.tick()
                except Exception as e:
                    if not self.stop_event.is_set():
                        print(f"[BRIDGE] Push to B error: {e}")
            
            # Push to Pipeline C (Face Crop)
            if self.h264_src_c:
                try:
                    buffer_c = Gst.Buffer.new_allocate(None, len(data), None)
                    buffer_c.fill(0, data)
                    buffer_c.pts = pts
                    buffer_c.dts = dts
                    buffer_c.duration = duration
                    
                    self.h264_src_c.emit('push-buffer', buffer_c)
                    # Don't tick FPS here - counted on B only
                except Exception as e:
                    if not self.stop_event.is_set():
                        print(f"[BRIDGE] Push to C error: {e}")
        
        print("[BRIDGE] Worker thread stopped")
    
    def _on_tensor_sample(self, sink):
        """Process ML inference results from Pipeline B and update Kalman predictor."""
        if self.stop_event.is_set():
            return Gst.FlowReturn.OK
        
        sample = sink.emit('pull-sample')
        if not sample:
            return Gst.FlowReturn.OK
        
        self.fps_inference.tick()
        
        buffer = sample.get_buffer()
        if not buffer:
            return Gst.FlowReturn.OK
        
        pts = buffer.pts
        
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK
        
        try:
            buffer_size = len(map_info.data)
            is_uint8 = (buffer_size == TOTAL_TENSOR_SIZE)
            
            if not self.tensor_info_logged:
                dtype_str = 'UINT8 quantized (HTP)' if is_uint8 else 'FLOAT32'
                print(f"\n[TENSOR] Buffer: {buffer_size} bytes = {dtype_str}")
                self.tensor_info_logged = True
            
            if is_uint8:
                data = np.frombuffer(map_info.data, dtype=np.uint8)
                heatmap, bbox, landmark = parse_tensors_nhwc(data, is_quantized=True)
            else:
                with self.face_lock:
                    self.inference_count += 1
                return Gst.FlowReturn.OK
            
            faces = detect_faces(heatmap, bbox, landmark)
            
            # Map to camera coordinates
            for face in faces:
                x_cam, y_cam, w_cam, h_cam = map_to_camera_coords(
                    face['x'], face['y'], face['w'], face['h']
                )
                face['x_cam'] = x_cam
                face['y_cam'] = y_cam
                face['w_cam'] = w_cam
                face['h_cam'] = h_cam
                face['pts'] = pts
            
            with self.face_lock:
                self.faces = faces
                self.face_count = len(faces)
                self.inference_count += 1
                current_frame = self.inference_count
            
            # Process detections through multi-face manager
            active_trackers = self.multi_face_manager.process_detections(faces, pts)
            
            # Track detection timestamps for rolling average
            if faces:
                self.detection_timestamps.append(time.time())
                cutoff = time.time() - 2.0
                self.detection_timestamps = [t for t in self.detection_timestamps if t > cutoff]
            
            # Update last known bbox for OSD (use largest active tracker)
            if active_trackers:
                largest_tracker = max(active_trackers, key=lambda t: t.get_face_area())
                self.face_crop_manager.update_last_bbox(largest_tracker.last_detection)
            else:
                self.face_crop_manager.update_last_bbox(None)
            
            # Debug logging
            if faces:
                for f in faces:
                    self.face_debug_buffer.append(
                        f"{current_frame}:{f['w_cam']}x{f['h_cam']}@{f['score']:.0%}"
                    )
                
                if len(self.face_debug_buffer) >= self.face_debug_batch_size:
                    batch = self.face_debug_buffer[:self.face_debug_batch_size]
                    self.face_debug_buffer = self.face_debug_buffer[self.face_debug_batch_size:]
                    print(f"\n[FACES] {'; '.join(batch)}")
        
        except Exception as e:
            if self.inference_count < 5:
                print(f"\n[WARN] Tensor error: {e}")
        
        finally:
            buffer.unmap(map_info)
        
        return Gst.FlowReturn.OK
    
    def face_save_worker(self):
        """
        Worker thread for saving face crops with HRNet landmarks and ArcFace alignment.
        
        Step 5 - New architecture:
        - FaceLandmarkProcessor per tracker with Kalman + EMA
        - Quality gating based on smooth_scores
        - Aligned 112x112 faces for ArcFace
        """
        print("[FACE-SAVE] Worker thread started (Step 5 with FaceLandmarkProcessor)")
        
        # Statistics
        hrnet_infer_count = 0
        landmark_ready_count = 0
        landmark_skipped_count = 0
        total_aligned_count = 0
        
        # ArcFace reference points (for similarity transform)
        arcface_ref = np.array([
            ARCFACE_REF_LEFT_EYE,
            ARCFACE_REF_RIGHT_EYE,
            ARCFACE_REF_NOSE,
            ARCFACE_REF_MOUTH_LEFT,
            ARCFACE_REF_MOUTH_RIGHT
        ], dtype=np.float32)
        
        while not self.stop_event.is_set():
            try:
                job = self.face_save_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            
            if job is None:  # Poison pill
                break
            
            try:
                job_type = job.get('type', 'batch')
                buffer_data = job.get('buffer', [])
                tracker_id = job.get('tracker_id', 0)
                series_timestamp = job.get('series_timestamp', datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
                series_day_night = job.get('series_day_night', 'day')
                series_image_count = job.get('series_image_count', 0)
                landmark_processor = job.get('landmark_processor', None)
                
                ok_count = 0
                not_ok_count = 0
                batch_aligned_count = 0
                
                for idx, item in enumerate(buffer_data):
                    image = item['image']  # RGB numpy array
                    quality = item.get('quality')
                    crop_info = item.get('crop_info')  # CropInfo for landmark processor
                    
                    h, w = image.shape[:2]
                    
                    if quality is not None:
                        is_day = quality['is_day']
                        accepted = quality['accepted']  # = size_ok (sharpness checked after alignment)
                        # Use day_night from quality (day/night/twilight)
                        if idx == 0:
                            series_day_night = quality.get('day_night', 'day')
                    else:
                        is_day = True
                        accepted = True
                    
                    # Build base series directory
                    base_series_dir = os.path.join(
                        FACES_OUTPUT_DIR,
                        series_day_night,
                        series_timestamp
                    )
                    
                    # Filename base: {seq}_{WxH} (no sharpness - checked later on aligned face)
                    img_num = series_image_count + idx + 1
                    filename_base = f"{img_num:04d}_{w}x{h}"
                    
                    if not accepted:
                        # 1_NO_SIZE: crop too small (< 112x112) - save without landmarks
                        series_dir = os.path.join(base_series_dir, '1_NO_SIZE')
                        os.makedirs(series_dir, exist_ok=True)
                        
                        filepath = os.path.join(series_dir, f"{filename_base}.jpg")
                        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(filepath, bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        not_ok_count += 1
                    else:
                        # Quality accepted - process with HRNet + FaceLandmarkProcessor
                        landmark_result = None
                        aligned_face = None
                        image_to_save = image.copy()
                        save_folder = '6_OK'  # Default, may change based on status
                        filename_suffix = ""
                        
                        # Run HRNet + FaceLandmarkProcessor if available
                        if (self.hrnet is not None and self.hrnet.running and 
                            not self.hrnet.shutting_down and not self.stop_event.is_set() and
                            landmark_processor is not None and crop_info is not None):
                            try:
                                # Preprocess: padding to square + resize to 256x256
                                # This is EXACTLY what HRNet model will see
                                img_256, pad_info = preprocess_for_hrnet(image)
                                
                                # === DEBUG: Save 256x256 input to 2_TO_LANDMARK ===
                                to_landmark_dir = os.path.join(base_series_dir, '2_TO_LANDMARK')
                                os.makedirs(to_landmark_dir, exist_ok=True)
                                to_landmark_path = os.path.join(to_landmark_dir, f"{filename_base}.jpg")
                                bgr_256 = cv2.cvtColor(img_256, cv2.COLOR_RGB2BGR)
                                cv2.imwrite(to_landmark_path, bgr_256, [cv2.IMWRITE_JPEG_QUALITY, 95])
                                
                                # Get raw heatmaps from HRNet (pass preprocessed 256x256)
                                heatmaps = self.hrnet.infer(img_256)
                                hrnet_infer_count += 1
                                
                                if heatmaps is None:
                                    # 3_NO_LANDMARK: HRNet failed
                                    save_folder = '3_NO_LANDMARK'
                                else:
                                    # Process with FaceLandmarkProcessor (Kalman + EMA)
                                    landmark_result = landmark_processor.process(heatmaps, crop_info)
                                    
                                    if landmark_result.status == LandmarkStatus.READY:
                                        landmark_ready_count += 1
                                        
                                        # Draw 5 landmarks on image (green)
                                        for i, (x, y) in enumerate(landmark_result.landmarks_5):
                                            cv2.circle(image_to_save, (int(x), int(y)), 3, (0, 255, 0), -1)
                                        
                                        # === CHECK SHARPNESS ON ROI (original pixels) ===
                                        is_sharp, sharpness, threshold, roi_info = check_roi_sharpness(
                                            image, landmark_result.landmarks_5, is_day
                                        )
                                        
                                        if is_sharp and roi_info is not None:
                                            # Sharpness OK - save to 8_OK_SHARPNESS and do alignment
                                            save_folder = '8_OK_SHARPNESS'
                                            yaw = landmark_result.yaw_deg or 0
                                            pitch = landmark_result.pitch_deg or 0
                                            filename_suffix = f"_s{int(sharpness)}_t{int(threshold)}_y{yaw:+.0f}_p{pitch:+.0f}"
                                            
                                            # Create aligned face for ArcFace
                                            src_pts = landmark_result.landmarks_5
                                            tform, _ = cv2.estimateAffinePartial2D(
                                                src_pts, arcface_ref, method=cv2.LMEDS
                                            )
                                            if tform is not None:
                                                aligned_face = cv2.warpAffine(
                                                    image, tform,
                                                    (ARCFACE_OUTPUT_SIZE, ARCFACE_OUTPUT_SIZE),
                                                    flags=cv2.INTER_LINEAR
                                                )
                                                
                                                # Save aligned to 9_ALIGNED
                                                aligned_dir = os.path.join(base_series_dir, '9_ALIGNED')
                                                os.makedirs(aligned_dir, exist_ok=True)
                                                aligned_filename = f"{img_num:04d}_112x112_s{int(sharpness)}_y{yaw:+.0f}_p{pitch:+.0f}.jpg"
                                                aligned_filepath = os.path.join(aligned_dir, aligned_filename)
                                                aligned_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
                                                cv2.imwrite(aligned_filepath, aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                                                batch_aligned_count += 1
                                                total_aligned_count += 1
                                                
                                                # === ARCFACE BIOMETRIC ===
                                                if (self.arcface is not None and 
                                                    self.arcface.running and 
                                                    not self.stop_event.is_set()):
                                                    try:
                                                        # Get embedding
                                                        embedding = self.arcface.infer(aligned_face)
                                                        if embedding is not None:
                                                            self.arcface_infer_count += 1
                                                            
                                                            # Determine time of day
                                                            time_of_day = quality.get('day_night', 'day') if quality else 'day'
                                                            
                                                            # ===== NEW: Biometric Pool System =====
                                                            if self.pool_manager is not None:
                                                                matched_user, score, is_anchor = self.pool_manager.match(
                                                                    embedding, time_of_day
                                                                )
                                                                
                                                                if matched_user:
                                                                    # Update tracker biometric state (display feedback)
                                                                    # NOTE: Moved up to get tracker reference for door_signal_sent check
                                                                    with self.multi_face_manager.lock:
                                                                        if tracker_id in self.multi_face_manager.trackers:
                                                                            tracker = self.multi_face_manager.trackers[tracker_id]
                                                                            tracker.add_biometric_result(matched_user, score)
                                                                            
                                                                            # === DOOR ACCESS: Signal door open on recognition ===
                                                                            # Send only ONCE per tracker (deduplikacja - ochrona przed DDS)
                                                                            print(f"[STEP5][DEBUG] Door check: door_controller={self.door_controller is not None}, door_signal_sent={tracker.door_signal_sent}, user={matched_user}, score={score:.3f}")
                                                                            if self.door_controller is not None and not tracker.door_signal_sent:
                                                                                print(f"[STEP5][DEBUG] >>> Calling on_user_recognized for {matched_user}")
                                                                                self.door_controller.on_user_recognized(matched_user, tracker_id, score)
                                                                                tracker.door_signal_sent = True
                                                                                print(f"[STEP5][DEBUG] >>> door_signal_sent set to True for tracker {tracker_id}")
                                                                            
                                                                            # === SWITCHBOT LOCK: Signal unlock on recognition ===
                                                                            # Called on every recognition - controller manages state internally
                                                                            if self.switchbot_controller is not None:
                                                                                self.switchbot_controller.on_user_recognized(matched_user, tracker_id, score)
                                                                    
                                                                    # Add voting entry to batch buffer (economics will be processed on tracker lost)
                                                                    self.pool_manager.add_voting_entry(
                                                                        tracker_id=tracker_id,
                                                                        user=matched_user,
                                                                        winner_embedding=embedding,
                                                                        score=score,
                                                                        is_anchor=is_anchor,
                                                                        time_of_day=time_of_day,
                                                                        metadata=None  # Optional debug info
                                                                    )
                                                                    
                                                                    # Add to queue if calibration quality (NOT twilight)
                                                                    is_twilight = (time_of_day == 'twilight')
                                                                    
                                                                    if roi_info is not None and not is_twilight:
                                                                        is_calib_quality, calib_threshold = check_calibration_quality(
                                                                            sharpness, roi_info['eye_distance'], is_day
                                                                        )
                                                                        
                                                                        if is_calib_quality:
                                                                            # Check pose constraints
                                                                            yaw_val = landmark_result.yaw_deg or 0
                                                                            pitch_val = landmark_result.pitch_deg or 0
                                                                            yaw_ok = abs(yaw_val) <= self.pool_manager.max_yaw_deg
                                                                            pitch_ok = abs(pitch_val) <= self.pool_manager.max_pitch_deg
                                                                            
                                                                            if yaw_ok and pitch_ok:
                                                                                metadata = {
                                                                                    'tracker_id': tracker_id,
                                                                                    'sharpness': sharpness,
                                                                                    'yaw': landmark_result.yaw_deg,
                                                                                    'pitch': landmark_result.pitch_deg,
                                                                                    'timestamp_ns': crop_info.timestamp if crop_info else 0,
                                                                                    'is_day': is_day,
                                                                                    'is_twilight': is_twilight,
                                                                                    'score': score
                                                                                }
                                                                                added = self.pool_manager.add_to_queue(
                                                                                    user=matched_user,
                                                                                    raw_crop=image,
                                                                                    aligned_face=aligned_face,
                                                                                    embedding=embedding,
                                                                                    metadata=metadata
                                                                                )
                                                                                if added:
                                                                                    time_str = "Day" if is_day else "Night"
                                                                                    print(f"[QUEUE-ADD] {matched_user}/{time_str}: sharpness={sharpness:.0f}, yaw={yaw_val:+.1f}°, pitch={pitch_val:+.1f}°, score={score:.3f}")
                                                                            else:
                                                                                # DEBUG: Pose blocked queue entry
                                                                                print(f"[QUEUE-SKIP] Pose: yaw={yaw_val:+.1f}° (max ±{self.pool_manager.max_yaw_deg}), pitch={pitch_val:+.1f}° (max ±{self.pool_manager.max_pitch_deg})")
                                                                        else:
                                                                            # DEBUG: Sharpness blocked queue entry
                                                                            print(f"[QUEUE-SKIP] Sharpness: {sharpness:.0f} < {calib_threshold:.0f} (calib threshold)")
                                                                    elif is_twilight:
                                                                        # DEBUG: Twilight blocked queue entry
                                                                        print(f"[QUEUE-SKIP] Twilight mode - no queue entries")
                                                                    elif roi_info is None:
                                                                        # DEBUG: Missing ROI info
                                                                        print(f"[QUEUE-SKIP] roi_info is None")
                                                                else:
                                                                    # Unknown person - no match above threshold
                                                                    print(f"[BIOMETRIC] Unknown person: best_score={score:.3f} ({time_of_day})")
                                                            
                                                            # ===== LEGACY: Old BiometricMatcher =====
                                                            elif self.biometric_matcher is not None:
                                                                matched_user, score = self.biometric_matcher.match(embedding, time_of_day)
                                                                
                                                                # Update tracker biometric state
                                                                with self.multi_face_manager.lock:
                                                                    if tracker_id in self.multi_face_manager.trackers:
                                                                        tracker = self.multi_face_manager.trackers[tracker_id]
                                                                        tracker.add_biometric_result(matched_user, score)
                                                                        
                                                                        if matched_user:
                                                                            # === DOOR ACCESS: Signal door open on recognition (legacy) ===
                                                                            # Send only ONCE per tracker (deduplikacja - ochrona przed DDS)
                                                                            print(f"[STEP5][DEBUG] Legacy door check: door_controller={self.door_controller is not None}, door_signal_sent={tracker.door_signal_sent}, user={matched_user}, score={score:.3f}")
                                                                            if self.door_controller is not None and not tracker.door_signal_sent:
                                                                                print(f"[STEP5][DEBUG] >>> Calling on_user_recognized (legacy) for {matched_user}")
                                                                                self.door_controller.on_user_recognized(matched_user, tracker_id, score)
                                                                                tracker.door_signal_sent = True
                                                                                print(f"[STEP5][DEBUG] >>> door_signal_sent set to True for tracker {tracker_id}")
                                                                            
                                                                            # === SWITCHBOT LOCK: Signal unlock on recognition (legacy) ===
                                                                            if self.switchbot_controller is not None:
                                                                                self.switchbot_controller.on_user_recognized(matched_user, tracker_id, score)
                                                    
                                                    except Exception as e:
                                                        print(f"[BIOMETRIC] Error: {e}")
                                                        import traceback
                                                        traceback.print_exc()
                                        else:
                                            # Sharpness NOT OK - save to 7_NO_SHARPNESS, NO alignment
                                            save_folder = '7_NO_SHARPNESS'
                                            sharpness_val = sharpness if sharpness > 0 else 0
                                            threshold_val = threshold if threshold > 0 else 0
                                            yaw = landmark_result.yaw_deg or 0
                                            pitch = landmark_result.pitch_deg or 0
                                            filename_suffix = f"_s{int(sharpness_val)}_t{int(threshold_val)}_y{yaw:+.0f}_p{pitch:+.0f}"
                                    
                                    elif landmark_result.status == LandmarkStatus.SKIPPED_POSE:
                                        landmark_skipped_count += 1
                                        save_folder = '5_NO_POSE'
                                        # Add pose info to filename
                                        yaw = landmark_result.yaw_deg or 0
                                        pitch = landmark_result.pitch_deg or 0
                                        filename_suffix = f"_y{yaw:+.0f}_p{pitch:+.0f}"
                                        
                                        # Draw landmarks (yellow for pose rejected)
                                        if landmark_result.landmarks_5 is not None:
                                            for i, (x, y) in enumerate(landmark_result.landmarks_5):
                                                cv2.circle(image_to_save, (int(x), int(y)), 3, (0, 255, 255), -1)
                                    
                                    elif landmark_result.status in (LandmarkStatus.SKIPPED_LOW_QUALITY, 
                                                                     LandmarkStatus.SKIPPED_TOTAL_LOSS):
                                        landmark_skipped_count += 1
                                        save_folder = '4_NO_QUALITY'
                                        
                                    elif landmark_result.status == LandmarkStatus.ERROR:
                                        save_folder = '3_NO_LANDMARK'
                                        
                            except Exception as e:
                                print(f"\n[HRNET] Processing error: {e}")
                                save_folder = '3_NO_LANDMARK'
                        else:
                            # HRNet not available
                            save_folder = '3_NO_LANDMARK'
                        
                        # Save to appropriate folder
                        series_dir = os.path.join(base_series_dir, save_folder)
                        os.makedirs(series_dir, exist_ok=True)
                        
                        filepath = os.path.join(series_dir, f"{filename_base}{filename_suffix}.jpg")
                        bgr_image = cv2.cvtColor(image_to_save, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(filepath, bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        
                        if save_folder == '8_OK_SHARPNESS':
                            ok_count += 1
                        else:
                            not_ok_count += 1
                
                # Update global stats
                with self.face_crop_manager.lock:
                    self.face_crop_manager.total_saved += len(buffer_data)
                    self.face_crop_manager.total_ok += ok_count
                    self.face_crop_manager.total_not_ok += not_ok_count
                
                type_str = "Flush" if job_type == 'flush' else "Batch"
                aligned_str = f" ALIGNED={batch_aligned_count}" if batch_aligned_count > 0 else ""
                print(f"\n[FACE-SAVE] {type_str} T{tracker_id}: {len(buffer_data)} "
                      f"({series_day_night}: OK={ok_count} NO={not_ok_count}{aligned_str})")
                
                # === NEW: Biometric debug line for this tracker ===
                if self.pool_manager is not None or self.biometric_matcher is not None:
                    with self.multi_face_manager.lock:
                        if tracker_id in self.multi_face_manager.trackers:
                            tracker = self.multi_face_manager.trackers[tracker_id]
                            bio_debug = tracker.get_biometric_debug_line()
                            print(f"[T{tracker_id}] {bio_debug}")
                
            except Exception as e:
                print(f"\n[FACE-SAVE] Error: {e}")
                import traceback
                traceback.print_exc()
        
        # Final stats
        if hrnet_infer_count > 0:
            ready_pct = 100 * landmark_ready_count / hrnet_infer_count
            print(f"[FACE-SAVE] HRNet stats: infer={hrnet_infer_count}, "
                  f"ready={landmark_ready_count} ({ready_pct:.1f}%), "
                  f"skipped={landmark_skipped_count}, aligned={total_aligned_count}")
        
        print("[FACE-SAVE] Worker thread stopped")
    
    def _on_tracker_created(self, tracker_id: int):
        """
        Callback called when a new tracker is created.
        
        Notifies door controller about active tracker (turns on backlight).
        
        Args:
            tracker_id: ID of the newly created tracker
        """
        print(f"[STEP5][DEBUG] _on_tracker_created called: tracker_id={tracker_id}, door_controller={self.door_controller is not None}")
        if self.door_controller is not None:
            print(f"[STEP5][DEBUG] >>> Calling door_controller.on_tracker_active({tracker_id})")
            self.door_controller.on_tracker_active(tracker_id)
        
        # SwitchBot Lock: Notify tracker created (optional logging)
        if self.switchbot_controller is not None:
            self.switchbot_controller.on_tracker_created(tracker_id)
    
    def _on_tracker_lost(self, tracker):
        """
        Callback called when tracker is removed from MultiFaceManager.
        
        Processes batch voting and flushes the user's biometric queue to Dynamic Pool.
        Also notifies door controller about lost tracker.
        
        Args:
            tracker: FaceTracker instance that was lost
        """
        # Notify door controller
        print(f"[STEP5][DEBUG] _on_tracker_lost called: tracker_id={tracker.tracker_id}, door_controller={self.door_controller is not None}")
        if self.door_controller is not None:
            print(f"[STEP5][DEBUG] >>> Calling door_controller.on_tracker_lost({tracker.tracker_id})")
            self.door_controller.on_tracker_lost(tracker.tracker_id)
        
        # SwitchBot Lock: Notify tracker lost (triggers auto-lock timer if no active recognitions)
        if self.switchbot_controller is not None:
            self.switchbot_controller.on_tracker_lost(tracker.tracker_id)
        
        if self.pool_manager is None:
            return
        
        tracker_id = tracker.tracker_id
        
        # Get user/time_of_day from voting buffer BEFORE process_tracker_lost
        # (buffer is deleted inside process_tracker_lost)
        buffer = self.pool_manager.voting_buffers.get(tracker_id)
        buffer_user = buffer.user_name if buffer else None
        buffer_time = buffer.time_of_day if buffer else None
        
        # Process batch voting + queue flush
        # This will:
        # 1. Sample max 100 voting entries from tracker's buffer
        # 2. Execute batch economics (Zero-Sum, Shame, Maintenance)
        # 3. Flush queue to Dynamic Pool
        # 4. Cleanup voting buffer
        transferred = self.pool_manager.process_tracker_lost(tracker_id)
        
        if transferred > 0:
            print(f"[TRACKER-{tracker_id}] Queue flush: {transferred} entries transferred to Dynamic Pool")
        
        # Queue integrity updates for changed slots (non-blocking)
        if self.pool_integrity is not None and buffer_user is not None:
            actual_time = 'day' if buffer_time == 'twilight' else buffer_time
            user_pool = self.pool_manager.users.get(buffer_user)
            if user_pool:
                changed = user_pool.get_and_clear_changed_slots(actual_time)
                if changed:
                    self.pool_integrity.queue_slot_updates(
                        buffer_user, actual_time, changed
                    )
    
    def _on_display_state_changed(self, new_state: bool):
        """
        Callback invoked when the HDMI display state changes.

        Sets the restart_requested flag and initiates a graceful shutdown.
        Systemd (or a supervising script) should restart the process,
        which will then detect the new display state.

        Args:
            new_state: True if HDMI was connected, False if disconnected
        """
        state_str = "CONNECTED" if new_state else "DISCONNECTED"
        mode_str = "DISPLAY" if new_state else "HEADLESS"
        
        print(f"\n[DISPLAY] *** HDMI state changed to {state_str} ***")
        print(f"[DISPLAY] Requesting restart to switch to {mode_str} mode...")
        
        self.restart_requested = True
        self.stop_event.set()
        
        # Schedule graceful shutdown
        if self.loop and self.loop.is_running():
            GLib.idle_add(self.safe_stop)
    
    def _on_message_a(self, bus, message):
        """Handle messages from Pipeline A."""
        return self._on_message(bus, message, "A")
    
    def _on_message_b(self, bus, message):
        """Handle messages from Pipeline B."""
        return self._on_message(bus, message, "B")
    
    def _on_message_c(self, bus, message):
        """Handle messages from Pipeline C."""
        return self._on_message(bus, message, "C")
    
    def _on_message(self, bus, message, pipeline_name):
        """Common message handler for all 3 pipelines."""
        t = message.type
        
        if t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            err_msg = str(err.message).lower() if err.message else ""
            debug_msg = str(debug).lower() if debug else ""
            combined_msg = err_msg + " " + debug_msg
            
            print(f"\n[ERROR-{pipeline_name}] {err.message}")
            if debug:
                print(f"[DEBUG-{pipeline_name}] {debug}")
            
            if pipeline_name == "A":
                self.pipeline_a_error = err.message
                
                # === EGL/DRM ERROR DETECTION (only in DISPLAY mode for Pipeline A) ===
                if not self.headless_mode:
                    # Check if this is a fatal EGL/DRM error
                    is_fatal = any(pattern in combined_msg for pattern in self._egl_fatal_patterns)
                    is_transient = any(pattern in combined_msg for pattern in self._egl_transient_patterns)
                    
                    if is_fatal and not is_transient:
                        now = time.time()
                        
                        # Reset counter if too much time passed since last error
                        if now - self._last_egl_error_time > self._egl_error_timeout:
                            if self._egl_error_count > 0:
                                print(f"[EGL-DRM] Error timeout ({self._egl_error_timeout}s) - resetting counter")
                            self._egl_error_count = 0
                        
                        self._egl_error_count += 1
                        self._last_egl_error_time = now
                        
                        print(f"[EGL-DRM] Fatal error detected ({self._egl_error_count}/{self._egl_error_threshold})")
                        
                        if self._egl_error_count >= self._egl_error_threshold:
                            # === LAST RESORT: Check LT9611 before confirming disconnect ===
                            print(f"[EGL-DRM] Threshold reached - checking LT9611 as last resort...")
                            lt9611_connected = self.display_detector.check_lt9611_connected()
                            
                            if lt9611_connected:
                                # LT9611 says connected - this was a false alarm!
                                print(f"[EGL-DRM] LT9611 confirms CONNECTED - resetting error counter (false alarm)")
                                self._egl_error_count = 0
                                # Don't shutdown, continue running
                                return True
                            else:
                                # LT9611 confirms disconnected or no logs - proceed with restart
                                print(f"[EGL-DRM] LT9611 confirms DISCONNECTED - requesting restart to HEADLESS mode")
                                self._egl_error_count = 0
                                self.restart_requested = True
                                if not self.shutdown_in_progress:
                                    self.stop_event.set()
                                    GLib.idle_add(self.safe_stop)
                                return True
                        else:
                            # Haven't reached threshold yet - don't shutdown
                            print(f"[EGL-DRM] Waiting for more errors before disconnect ({self._egl_error_count}/{self._egl_error_threshold})")
                            return True
                    elif is_transient:
                        print(f"[EGL-DRM] Transient error (ignored): {err.message[:50]}...")
                        # Don't count transient errors, but also don't shutdown immediately
                        # Let the pipeline try to recover
                        return True
                    
            elif pipeline_name == "B":
                self.pipeline_b_error = err.message
            else:
                self.pipeline_c_error = err.message
            
            # Initiate graceful shutdown for non-EGL errors or Pipeline B/C errors
            if not self.shutdown_in_progress:
                self.stop_event.set()
                GLib.idle_add(self.safe_stop)
        
        elif t == Gst.MessageType.WARNING:
            warn, _ = message.parse_warning()
            msg = str(warn.message)
            # Filter out known cosmetic warnings
            if 'GBM' not in msg and 'EglFormatQualifier' not in msg:
                print(f"\n[WARN-{pipeline_name}] {warn.message}")
        
        elif t == Gst.MessageType.EOS:
            print(f"\n[EOS-{pipeline_name}]")
            if not self.shutdown_in_progress:
                # If EOS comes from Pipeline A (RTSP source), request restart
                if pipeline_name == 'A':
                    print("[RTSP-ERROR] Pipeline A received EOS - connection lost, requesting restart...")
                    self.rtsp_error_restart = True
                self.stop_event.set()
                GLib.idle_add(self.safe_stop)
        
        elif t == Gst.MessageType.STATE_CHANGED:
            if message.src in (self.pipeline_a, self.pipeline_b, self.pipeline_c):
                old, new, _ = message.parse_state_changed()
                if new == Gst.State.PLAYING:
                    print(f"[STATE-{pipeline_name}] PLAYING")
                    # Reset EGL error counter on successful state change to PLAYING
                    if pipeline_name == 'A' and not self.headless_mode:
                        if self._egl_error_count > 0:
                            print(f"[EGL-DRM] Pipeline A PLAYING - resetting error counter")
                        self._egl_error_count = 0
                        self._last_successful_frame_time = time.time()
        
        return True
    
    def update_overlay(self):
        """Update OSD text and bbox display."""
        if self.stop_event.is_set():
            return False
        
        # Skip OSD update in headless mode (no display elements)
        if self.headless_mode:
            return True
        
        self.perf_monitor.update()
        
        elapsed = time.time() - self.start_time if self.start_time else 0
        fps_disp = self.fps_display.get_fps()
        fps_bridge = self.fps_h264_bridge.get_fps()
        fps_infer = self.fps_inference.get_fps()
        fps_crop = self.fps_crop.get_fps()
        cpu = self.perf_monitor.get_cpu()
        gpu_freq = self.perf_monitor.get_gpu_freq()
        gpu_busy = self.perf_monitor.get_gpu_busy()
        
        face_stats = self.face_crop_manager.get_stats()
        tracker_stats = self.multi_face_manager.get_stats()
        
        with self.face_lock:
            face_count = self.face_count
            faces = self.faces.copy()
        
        # Detection rate (rolling average over 2 seconds)
        now = time.time()
        cutoff = now - 2.0
        recent_detections = [t for t in self.detection_timestamps if t > cutoff]
        det_per_sec = len(recent_detections) / 2.0
        
        # Tracker status
        tracker_str = f"T:{tracker_stats['active']}"
        if tracker_stats['grace'] > 0:
            tracker_str += f"+{tracker_stats['grace']}"
        
        face_info = ""
        if faces:
            for i, f in enumerate(faces[:3]):
                face_info += f" [{i+1}:{f['score']:.0%}]"
        
        # Show OK/NOT_OK stats
        saved_info = f"OK:{face_stats['total_ok']} NO:{face_stats['total_not_ok']}"
        
        # ArcFace inference count (without aggregated bio info - details are in line2)
        arcface_info = ""
        if self.pool_manager is not None or self.biometric_matcher is not None:
            arcface_info = f" AF:{self.arcface_infer_count}"
        
        # Line 1: Main stats
        line1 = (f"MULTI | D:{fps_disp:.0f} B:{fps_bridge:.0f} I:{fps_infer:.0f} C:{fps_crop:.0f} | "
                f"Faces:{face_count}{face_info} Det:{det_per_sec:.0f}/s | {tracker_str} {saved_info}{arcface_info} | "
                f"CPU:{cpu}% GPU:{gpu_busy}% | {elapsed:.0f}s")
        
        # Line 2: Per-tracker biometric debug (sliding window + MAX)
        line2_parts = []
        if self.pool_manager is not None or self.biometric_matcher is not None:
            with self.multi_face_manager.lock:
                # Sort trackers by ID for consistent display
                sorted_trackers = sorted(self.multi_face_manager.trackers.items(), key=lambda x: x[0])
                for tid, tracker in sorted_trackers[:3]:  # Max 3 trackers on OSD
                    bio_debug = tracker.get_biometric_debug_line()
                    line2_parts.append(f"[T{tid}] {bio_debug}")
        
        if line2_parts:
            line2 = " | ".join(line2_parts)
            text = f"{line1}\n{line2}"
        else:
            text = line1
        
        if self.overlay_info:
            self.overlay_info.set_property('text', text)
        
        # Update bbox on shaders
        self.update_bbox_display()
        
        return True
    
    def stats_thread(self):
        """Background stats thread."""
        while not self.stop_event.is_set():
            time.sleep(1.0)
            
            # Don't print during shutdown
            if self.stop_event.is_set() or self.shutdown_in_progress:
                break
            
            self.perf_monitor.update()
            
            fps_disp = self.fps_display.get_fps()
            fps_bridge = self.fps_h264_bridge.get_fps()
            fps_infer = self.fps_inference.get_fps()
            fps_crop = self.fps_crop.get_fps()
            cpu = self.perf_monitor.get_cpu()
            gpu_freq = self.perf_monitor.get_gpu_freq()
            gpu_busy = self.perf_monitor.get_gpu_busy()
            
            face_stats = self.face_crop_manager.get_stats()
            tracker_stats = self.multi_face_manager.get_stats()
            
            with self.face_lock:
                face_count = self.face_count
                infer_count = self.inference_count
            
            # Detection rate (rolling average over 2 seconds)
            now = time.time()
            cutoff = now - 2.0
            recent_detections = [t for t in self.detection_timestamps if t > cutoff]
            det_per_sec = len(recent_detections) / 2.0
            
            # Tracker stats
            tracker_info = f"T:{tracker_stats['active']}"
            if tracker_stats['grace'] > 0:
                tracker_info += f"+{tracker_stats['grace']}"
            tracker_info += f" buf:{tracker_stats['buffered_crops']}"
            
            # Show OK/NOT_OK stats
            saved_info = f"OK:{face_stats['total_ok']} NO:{face_stats['total_not_ok']}"
            
            stats_line = (f"\r[STATS] D:{fps_disp:.0f} B:{fps_bridge:.0f} I:{fps_infer:.0f} C:{fps_crop:.0f} "
                         f"Faces:{face_count} Det:{det_per_sec:.0f}/s {saved_info} {tracker_info} "
                         f"CPU:{cpu}% GPU:{gpu_freq}MHz/{gpu_busy}%  ")
            
            sys.stdout.write(stats_line)
            sys.stdout.flush()
    
    def input_thread(self):
        """Thread handling 'q' input."""
        while not self.stop_event.is_set():
            if select.select([sys.stdin], [], [], 1.0)[0]:
                try:
                    line = sys.stdin.readline().strip().lower()
                    if line == 'q':
                        print("\n\n[INFO] User requested stop...")
                        self.stop_event.set()
                        GLib.idle_add(self.safe_stop)
                        break
                except:
                    break
    
    def _wait_for_eos(self, pipeline, timeout_sec=3):
        """Wait for EOS message from pipeline with timeout."""
        if not pipeline:
            return False
        
        bus = pipeline.get_bus()
        if not bus:
            return False
        
        # Wait for EOS or ERROR with timeout
        msg = bus.timed_pop_filtered(
            timeout_sec * Gst.SECOND,
            Gst.MessageType.EOS | Gst.MessageType.ERROR
        )
        
        if msg:
            if msg.type == Gst.MessageType.EOS:
                return True
            elif msg.type == Gst.MessageType.ERROR:
                err, _ = msg.parse_error()
                print(f"[SHUTDOWN] Error during drain: {err.message}")
                return False
        else:
            print(f"[SHUTDOWN] Timeout waiting for EOS ({timeout_sec}s)")
            return False
    
    def _drain_appsink(self, sink, sink_name):
        """Disable signals and drain pending buffers from an appsink."""
        if not sink:
            return
        
        try:
            # Disable signal emission to prevent callback deadlock
            sink.set_property('emit-signals', False)
            
            # Drain any pending buffers using NON-BLOCKING try-pull-sample
            # Parameter: timeout in nanoseconds (0 = return immediately)
            drained_count = 0
            while True:
                sample = sink.emit('try-pull-sample', 0)  # 0 = no wait
                if sample is None:
                    break
                drained_count += 1
                if drained_count > 100:  # Safety limit
                    break
            
            if drained_count > 0:
                print(f"[DRAIN] {sink_name}: drained {drained_count} buffers")
            else:
                print(f"[DRAIN] {sink_name}: empty")
        except Exception as e:
            print(f"[DRAIN] {sink_name} error: {e}")
    
    def _disable_and_drain_all_sinks(self):
        """Disable signals and drain all appsinks before shutdown."""
        print("[SHUTDOWN] Disabling appsink signals and draining buffers...")
        
        # Pipeline B - tensor_sink only (ML inference)
        if self.pipeline_b:
            tensor_sink = self.pipeline_b.get_by_name('tensor_sink')
            self._drain_appsink(tensor_sink, 'tensor_sink')
        
        # Pipeline C - crop_sink (GPU Face Crop)
        if self.pipeline_c:
            crop_sink = self.pipeline_c.get_by_name('crop_sink')
            self._drain_appsink(crop_sink, 'crop_sink')
        
        # Pipeline A - h264_sink (H.264 bridge)
        if self.pipeline_a:
            h264_sink = self.pipeline_a.get_by_name('h264_sink')
            self._drain_appsink(h264_sink, 'h264_sink')
    
    def safe_stop(self):
        """
        Unified graceful shutdown for 3-pipeline architecture.
        
        Safe to call from any context (GLib idle_add or direct call).
        Handles both headless mode and display mode with HDMI hot-plug.
        
        Strategy:
        - Emergency timeout (10s) prevents infinite hang
        - All workers and daemons stopped first
        - Pipeline A handled specially when HDMI disconnected (non-blocking)
        - loop.quit() called if GLib loop is running
        - OS handles final cleanup at process exit
        """
        if self.shutdown_in_progress:
            return False  # Already shutting down
        
        self.shutdown_in_progress = True
        print("\n[SHUTDOWN] Starting graceful shutdown...")
        
        # Emergency timeout - if anything hangs for >10s, force exit
        def emergency_exit():
            print("\n[SHUTDOWN] EMERGENCY TIMEOUT - forcing exit!")
            os._exit(1)
        
        emergency_timer = Timer(10.0, emergency_exit)
        emergency_timer.daemon = True
        emergency_timer.start()
        
        try:
            # Signal all threads to stop
            self.stop_event.set()
            
            # Stop display monitor (prevents new HDMI callbacks)
            if hasattr(self, 'display_detector') and self.display_detector:
                self.display_detector.stop_monitor()
            
            time.sleep(0.3)  # Give callbacks time to notice stop_event
            
            # Stop bridge worker and drain queue
            print("[SHUTDOWN] Stopping bridge worker...")
            try:
                self.bridge_queue.put_nowait(None)  # Poison pill
            except queue.Full:
                pass
            while not self.bridge_queue.empty():
                try:
                    self.bridge_queue.get_nowait()
                except queue.Empty:
                    break
            if self.bridge_worker_thread and self.bridge_worker_thread.is_alive():
                self.bridge_worker_thread.join(timeout=1.0)
            
            # Flush all active trackers (save pending data)
            print("[SHUTDOWN] Flushing all trackers...")
            if hasattr(self, 'multi_face_manager') and self.multi_face_manager:
                self.multi_face_manager.flush_all()
            
            # Stop face save worker
            print("[SHUTDOWN] Stopping face save worker...")
            try:
                self.face_save_queue.put_nowait(None)  # Poison pill
            except queue.Full:
                pass
            if self.face_save_thread and self.face_save_thread.is_alive():
                self.face_save_thread.join(timeout=2.0)
            
            # Stop HRNet wrapper daemon
            if self.hrnet is not None:
                print("[SHUTDOWN] Stopping HRNet wrapper...")
                try:
                    self.hrnet.stop()
                except Exception as e:
                    print(f"[SHUTDOWN] HRNet stop error: {e}")
            
            # Stop ArcFace wrapper daemon
            if self.arcface is not None:
                print("[SHUTDOWN] Stopping ArcFace wrapper...")
                try:
                    self.arcface.stop()
                except Exception as e:
                    print(f"[SHUTDOWN] ArcFace stop error: {e}")
            
            # Stop Door Access Controller
            if self.door_controller is not None:
                print("[SHUTDOWN] Stopping Door Access Controller...")
                try:
                    self.door_controller.shutdown()
                except Exception as e:
                    print(f"[SHUTDOWN] Door controller stop error: {e}")
            
            # Stop SwitchBot Lock Controller
            if self.switchbot_controller is not None:
                print("[SHUTDOWN] Stopping SwitchBot Lock Controller...")
                try:
                    self.switchbot_controller.stop()
                except Exception as e:
                    print(f"[SHUTDOWN] SwitchBot controller stop error: {e}")
            
            # Shutdown Pool Integrity (final scan + backup, then stop worker)
            if self.pool_integrity is not None:
                print("[SHUTDOWN] Stopping Pool Integrity Manager (final scan + backup)...")
                try:
                    self.pool_integrity.shutdown()
                except Exception as e:
                    print(f"[SHUTDOWN] Pool integrity shutdown error: {e}")
            
            # Log biometric stats
            if self.pool_manager is not None:
                try:
                    stats = self.pool_manager.get_stats()
                    print(f"[BIOMETRIC_POOL] Final: matches={stats['total_matches']}, comparisons={stats['total_comparisons']}")
                    for user_name, user_stats in stats.get('users', {}).items():
                        print(f"[BIOMETRIC_POOL]   {user_name}: Day={user_stats['day_dynamic_points']}pts, "
                              f"Night={user_stats['night_dynamic_points']}pts, "
                              f"queues={user_stats['day_queue']}/{user_stats['night_queue']}")
                except Exception as e:
                    print(f"[SHUTDOWN] Biometric stats error: {e}")
            elif self.biometric_matcher is not None:
                try:
                    stats = self.biometric_matcher.get_stats()
                    print(f"[BIOMETRIC] Final: matches={stats['total_matches']}, comparisons={stats['total_comparisons']}")
                except Exception as e:
                    print(f"[SHUTDOWN] Biometric stats error: {e}")
            
            # Flush debug buffer
            if self.face_debug_buffer:
                print(f"\n[FACES] {'; '.join(self.face_debug_buffer)}")
                self.face_debug_buffer = []
            
            # Disable signals and drain appsinks
            print("[SHUTDOWN] Draining appsinks...")
            self._disable_and_drain_all_sinks()
            
            # PAUSE Pipeline C (Face Crop) - no display, should be fast
            if self.pipeline_c:
                print("[SHUTDOWN] Pausing Pipeline C (Face Crop)...")
                self.pipeline_c.set_state(Gst.State.PAUSED)
            
            # PAUSE Pipeline B (ML) - no display, should be fast
            if self.pipeline_b:
                print("[SHUTDOWN] Pausing Pipeline B (ML)...")
                self.pipeline_b.set_state(Gst.State.PAUSED)
            
            # Pipeline A - special handling for HDMI disconnect
            if self.pipeline_a:
                print("[SHUTDOWN] Stopping Pipeline A (Display)...")
                
                if self.headless_mode:
                    # Headless mode: no glimagesink, safe to pause directly
                    self.pipeline_a.set_state(Gst.State.PAUSED)
                    print("[SHUTDOWN] Pipeline A: paused (headless)")
                    
                elif hasattr(self, 'restart_requested') and self.restart_requested:
                    # HDMI was disconnected - glimagesink may block on EGL/DRM operations!
                    # Try to unblock with FLUSH_START first
                    print("[SHUTDOWN] Pipeline A: HDMI disconnected, sending FLUSH_START...")
                    
                    try:
                        # Element is named 'sink' in pipeline definition (glimagesink ... name=sink)
                        glimagesink = self.pipeline_a.get_by_name('sink')
                        if glimagesink:
                            sink_pad = glimagesink.get_static_pad('sink')
                            if sink_pad:
                                sink_pad.send_event(Gst.Event.new_flush_start())
                                print("[SHUTDOWN] Pipeline A: FLUSH_START sent to glimagesink")
                        else:
                            print("[SHUTDOWN] Pipeline A: sink element not found")
                    except Exception as e:
                        print(f"[SHUTDOWN] Pipeline A: FLUSH_START failed: {e}")
                    
                    # Give streaming thread time to unblock
                    time.sleep(0.1)
                    
                    # Start state change in background thread, don't wait
                    print("[SHUTDOWN] Pipeline A: non-blocking stop...")
                    
                    def stop_pipeline_a_background():
                        try:
                            self.pipeline_a.set_state(Gst.State.NULL)
                        except:
                            pass
                    
                    bg_thread = Thread(target=stop_pipeline_a_background, daemon=True)
                    bg_thread.start()
                    # DON'T join - let it hang if needed, we continue to loop.quit()
                    print("[SHUTDOWN] Pipeline A: background stop initiated (not waiting)")
                    
                else:
                    # Normal shutdown with HDMI connected
                    self.pipeline_a.set_state(Gst.State.PAUSED)
                    print("[SHUTDOWN] Pipeline A: paused")
            
            # Quit GLib main loop if running
            if self.loop and self.loop.is_running():
                self.loop.quit()
            
            print("[SHUTDOWN] Complete - OS will cleanup resources at exit")
            
        finally:
            # Cancel emergency timer
            emergency_timer.cancel()
        
        return False  # For GLib.idle_add compatibility
    
    def run(self):
        """Main run loop for 3-pipeline architecture."""
        print("\n" + "=" * 70)
        print(" STEP 5: Face Detection + HRNet Landmarks + ArcFace Biometric")
        print("=" * 70)
        print(f" Pipeline A: RTSP -> Display (split-view) + H.264 distribution")
        print(f" Pipeline B: H.264 -> Decode -> ML Inference (HTP)")
        print(f" Pipeline C: H.264 -> Decode -> GPU Undistort -> HRNet -> ArcFace")
        print(f" Detection Model: {MODEL_PATH}")
        if HRNET_ENABLED:
            print(f" Landmark Model: {HRNET_MODEL_PATH}")
        if ARCFACE_BIOMETRIC_ENABLED:
            print(f" Biometric Model: {ARCFACE_BIOMETRIC_MODEL_PATH}")
        print(f" Heatmap: {MODEL_HM_WIDTH}x{MODEL_HM_HEIGHT} (stride {MODEL_STRIDE})")
        print(f" Threshold: {DETECTION_THRESHOLD}, NMS IoU: {NMS_IOU_THRESHOLD}")
        print(f" Kalman: min={KALMAN_MIN_MEASUREMENTS}, margin={KALMAN_SAFETY_MARGIN:.0%}-{KALMAN_SAFETY_MARGIN + KALMAN_MAX_VELOCITY_MARGIN:.0%}, damping={KALMAN_VELOCITY_DAMPING}")
        print(f" Crop: max {FACE_CROP_MAX_SIZE}x{FACE_CROP_MAX_SIZE} -> {FACES_OUTPUT_DIR}")
        print(" Press 'q' + Enter to stop")
        print("=" * 70 + "\n")
        
        # Start HRNet wrapper daemon (Step 5)
        if self.hrnet is not None:
            print("[INFO] Starting HRNet wrapper daemon...")
            if not self.hrnet.start():
                print("[ERROR] Failed to start HRNet wrapper")
                print("[INFO] Continuing without landmark detection")
                self.hrnet = None
        
        # Start ArcFace wrapper daemon
        if self.arcface is not None:
            print("[INFO] Starting ArcFace wrapper daemon...")
            if not self.arcface.start():
                print("[ERROR] Failed to start ArcFace wrapper")
                print("[INFO] Continuing without biometric recognition")
                self.arcface = None
        
        # ===== NEW: Biometric Pool System =====
        if self.hrnet is not None and self.arcface is not None and BIOMETRIC_POOL_ENABLED:
            print("[INFO] Initializing Biometric Pool Manager...")
            pool_base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), BIOMETRIC_POOL_BASE_DIR)
            
            # Integrity check BEFORE loading data
            print("[INFO] Running pool integrity boot check...")
            self.pool_integrity = PoolIntegrityManager(pool_base_dir)
            self.pool_integrity.run_boot_check()
            
            # Load verified data
            self.pool_manager = BiometricPoolManager(pool_base_dir, _config)
            self.pool_manager.load_all_users()
            
            # Generate embeddings for anchors that don't have .emb files
            print("[INFO] Checking anchor embeddings...")
            self.pool_manager.generate_missing_anchor_embeddings(self.hrnet, self.arcface)
            
            # Start background integrity worker (hashing + periodic scan + backup)
            self.pool_integrity.start_worker()
            
            pool_stats = self.pool_manager.get_stats()
            if pool_stats['total_users'] > 0:
                print(f"[INFO] Biometric Pool ENABLED with {pool_stats['total_users']} users")
                for user_name, user_stats in pool_stats.get('users', {}).items():
                    print(f"[INFO]   {user_name}: Day anchors={user_stats['day_anchors']}, Night anchors={user_stats['night_anchors']}")
            else:
                print(f"[WARNING] No users loaded - biometric pool DISABLED")
                self.pool_integrity.shutdown()
                self.pool_integrity = None
                self.pool_manager = None
        
        # ===== Door Access Controller =====
        if DOOR_ACCESS_ENABLED:
            print("[INFO] Initializing Door Access Controller...")
            log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DOOR_ACCESS_LOG_FILE)
            self.door_controller = DoorAccessController(
                camera_ip=DOOR_ACCESS_CAMERA_IP,
                username=DOOR_ACCESS_USERNAME,
                password=DOOR_ACCESS_PASSWORD,
                log_file=log_file_path,
                backlight_min_on_time=DOOR_ACCESS_BACKLIGHT_MIN_ON,
                backlight_min_off_time=DOOR_ACCESS_BACKLIGHT_MIN_OFF,
                backlight_min_request_interval=DOOR_ACCESS_BACKLIGHT_MIN_INTERVAL,
                door_cooldown_after_all_lost=DOOR_ACCESS_COOLDOWN,
                enabled=True,
            )
            print(f"[INFO] Door Access Controller ENABLED")
        
        # ===== SwitchBot Lock Ultra Controller =====
        if SWITCHBOT_LOCK_ENABLED:
            print("[INFO] Initializing SwitchBot Lock Controller...")
            try:
                self.switchbot_controller = SwitchBotAccessController(SWITCHBOT_LOCK_CONFIG)
                if self.switchbot_controller.is_enabled:
                    print(f"[INFO] SwitchBot Lock Controller ENABLED")
                else:
                    print(f"[WARNING] SwitchBot Lock Controller failed to initialize")
                    self.switchbot_controller = None
            except Exception as e:
                print(f"[ERROR] SwitchBot Lock Controller init failed: {e}")
                import traceback
                traceback.print_exc()
                self.switchbot_controller = None
        
        # ===== LEGACY: Old AnchorManager (fallback when pool disabled) =====
        elif self.hrnet is not None and self.arcface is not None and ARCFACE_BIOMETRIC_ENABLED:
            print("[INFO] Loading anchor embeddings (legacy mode)...")
            anchors_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ARCFACE_BIOMETRIC_ANCHORS_DIR)
            self.anchor_manager = AnchorManager(anchors_path, self.hrnet, self.arcface)
            if self.anchor_manager.load_anchors():
                self.biometric_matcher = BiometricMatcher(self.anchor_manager)
                print(f"[INFO] Biometric matching ENABLED (legacy)")
            else:
                print(f"[WARNING] No anchors loaded - biometric matching DISABLED")
                self.anchor_manager = None
                self.biometric_matcher = None
        
        # Start background threads
        Thread(target=self.stats_thread, daemon=True).start()
        Thread(target=self.input_thread, daemon=True).start()
        
        self.loop = GLib.MainLoop()
        
        # Bbox update timer (200ms for smooth display)
        GLib.timeout_add(200, self.update_overlay)
        
        # Build Pipeline A (Display or Headless based on HDMI state)
        if self.headless_mode:
            print("[INFO] Building Pipeline A (HEADLESS - no display)...")
            if not self.build_pipeline_a_headless():
                print("[FATAL] Failed to build Pipeline A (headless)")
                if self.hrnet:
                    self.hrnet.stop()
                if self.arcface:
                    self.arcface.stop()
                return False
        else:
            print("[INFO] Building Pipeline A (Display + H.264 distribution)...")
            if not self.build_pipeline_a():
                print("[FATAL] Failed to build Pipeline A")
                if self.hrnet:
                    self.hrnet.stop()
                if self.arcface:
                    self.arcface.stop()
                return False
        
        # Build Pipeline B (ML Inference)
        print("[INFO] Building Pipeline B (ML Inference)...")
        if not self.build_pipeline_b():
            print("[FATAL] Failed to build Pipeline B")
            self.pipeline_a.set_state(Gst.State.NULL)
            if self.hrnet:
                self.hrnet.stop()
            if self.arcface:
                self.arcface.stop()
            return False
        
        # Build Pipeline C (Face Crop)
        print("[INFO] Building Pipeline C (Face Crop)...")
        if not self.build_pipeline_c():
            print("[FATAL] Failed to build Pipeline C")
            self.pipeline_b.set_state(Gst.State.NULL)
            self.pipeline_a.set_state(Gst.State.NULL)
            if self.hrnet:
                self.hrnet.stop()
            if self.arcface:
                self.arcface.stop()
            return False
        
        # Setup message handlers
        bus_a = self.pipeline_a.get_bus()
        bus_a.add_signal_watch()
        bus_a.connect('message', self._on_message_a)
        
        bus_b = self.pipeline_b.get_bus()
        bus_b.add_signal_watch()
        bus_b.connect('message', self._on_message_b)
        
        bus_c = self.pipeline_c.get_bus()
        bus_c.add_signal_watch()
        bus_c.connect('message', self._on_message_c)
        
        # Start Pipeline B first (ML - waits for data)
        print("[INFO] Starting Pipeline B (ML)...")
        ret_b = self.pipeline_b.set_state(Gst.State.PLAYING)
        if ret_b == Gst.StateChangeReturn.FAILURE:
            print("[ERROR] Failed to start Pipeline B")
            self.safe_stop()
            return False
        
        # Start Pipeline C (Face Crop - waits for data)
        print("[INFO] Starting Pipeline C (Face Crop)...")
        ret_c = self.pipeline_c.set_state(Gst.State.PLAYING)
        if ret_c == Gst.StateChangeReturn.FAILURE:
            print("[ERROR] Failed to start Pipeline C")
            self.safe_stop()
            return False
        
        # Start bridge worker thread (distributes H.264 to B and C)
        print("[INFO] Starting Bridge Worker...")
        self.bridge_worker_thread = Thread(target=self.bridge_worker, daemon=True)
        self.bridge_worker_thread.start()
        
        # Start face save worker thread
        print("[INFO] Starting Face Save Worker...")
        self.face_save_thread = Thread(target=self.face_save_worker, daemon=True)
        self.face_save_thread.start()
        
        # Start Pipeline A (this starts the data flow)
        print("[INFO] Starting Pipeline A (Display)...")
        ret_a = self.pipeline_a.set_state(Gst.State.PLAYING)
        if ret_a == Gst.StateChangeReturn.FAILURE:
            print("[ERROR] Failed to start Pipeline A")
            self.safe_stop()
            return False
        
        self.start_time = time.time()
        print("[OK] All 3 pipelines running\n")
        
        # Start display monitor for hot-plug detection
        # Option C: Only monitor in HEADLESS mode (looking for monitor connection)
        # In DISPLAY mode, we detect disconnection via EGL/DRM errors instead
        if DISPLAY_RESTART_ON_CHANGE:
            if self.headless_mode:
                # HEADLESS: Monitor LT9611 for display connection
                self.display_detector.start_monitor_headless(
                    callback=self._on_display_state_changed,
                    interval_sec=DISPLAY_CHECK_INTERVAL
                )
            else:
                # DISPLAY: Don't monitor LT9611 - we use EGL/DRM error detection
                print(f"[DISPLAY] Using EGL/DRM error detection (threshold={self._egl_error_threshold}, timeout={self._egl_error_timeout}s)")
        
        try:
            self.loop.run()
        except KeyboardInterrupt:
            print("\n[INFO] Ctrl+C received...")
            self.safe_stop()
        
        return True


def boost_gpu():
    try:
        with open('/sys/class/kgsl/kgsl-3d0/devfreq/min_freq', 'w') as f:
            f.write('812000000')
        print("[INFO] GPU boost: 812MHz")
    except Exception:
        pass


def restore_gpu():
    try:
        with open('/sys/class/kgsl/kgsl-3d0/devfreq/min_freq', 'w') as f:
            f.write('315000000')
    except Exception:
        pass


def main():
    # =========================================================================
    # STARTUP DIAGNOSTICS - Debug for systemd vs manual execution differences
    # =========================================================================
    print("\n" + "=" * 70)
    print(" STARTUP DIAGNOSTICS (systemd vs manual debug)")
    print("=" * 70)
    
    # System uptime - how long since boot
    try:
        with open('/proc/uptime', 'r') as f:
            uptime_seconds = float(f.read().split()[0])
            uptime_min = int(uptime_seconds // 60)
            uptime_sec = int(uptime_seconds % 60)
            print(f"[DIAG] System uptime: {uptime_min}m {uptime_sec}s ({uptime_seconds:.1f}s total)")
    except Exception as e:
        print(f"[DIAG] System uptime: ERROR - {e}")
    
    # Current timestamp
    print(f"[DIAG] Start timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[DIAG] PID: {os.getpid()}")
    
    # Environment variables critical for proper operation
    env_vars = ['HOME', 'USER', 'XDG_RUNTIME_DIR', 'WAYLAND_DISPLAY', 'DISPLAY', 
                'LD_LIBRARY_PATH', 'PATH', 'PYTHONUNBUFFERED']
    print(f"\n[DIAG] === Environment Variables ===")
    for var in env_vars:
        value = os.environ.get(var, 'NOT SET')
        # Truncate long values for readability
        if len(str(value)) > 80:
            value = str(value)[:77] + "..."
        print(f"[DIAG]   {var}={value}")
    
    # Check critical device nodes
    print(f"\n[DIAG] === Device Nodes ===")
    devices_to_check = [
        ('/dev/kgsl-3d0', 'GPU Adreno'),
        ('/dev/dri/card0', 'DRM GPU'),
        ('/dev/dri/renderD128', 'DRM Render'),
        ('/sys/class/remoteproc', 'RemoteProc (DSP/NPU)'),
        ('/dev/ion', 'ION Memory'),
    ]
    for dev_path, dev_name in devices_to_check:
        exists = os.path.exists(dev_path)
        status = "OK" if exists else "MISSING"
        print(f"[DIAG]   {dev_path}: {status} ({dev_name})")
    
    # Check systemd service status for bluetooth
    print(f"\n[DIAG] === Service Status ===")
    services_to_check = ['bluetooth', 'weston', 'NetworkManager']
    for svc in services_to_check:
        try:
            result = subprocess.run(
                ['systemctl', 'is-active', svc], 
                capture_output=True, text=True, timeout=5
            )
            status = result.stdout.strip()
        except Exception as e:
            status = f"ERROR: {e}"
        print(f"[DIAG]   {svc}.service: {status}")
    
    # Check Bluetooth adapter availability
    print(f"\n[DIAG] === Bluetooth Adapter ===")
    try:
        result = subprocess.run(
            ['hciconfig'], 
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            # Parse hciconfig output for adapter status
            lines = result.stdout.strip().split('\n')
            for line in lines[:4]:  # First few lines
                print(f"[DIAG]   {line}")
        else:
            print(f"[DIAG]   No Bluetooth adapter found or hciconfig failed")
    except FileNotFoundError:
        print(f"[DIAG]   hciconfig not available")
    except Exception as e:
        print(f"[DIAG]   Bluetooth check error: {e}")
    
    # Check if running under systemd
    print(f"\n[DIAG] === Execution Context ===")
    ppid = os.getppid()
    try:
        with open(f'/proc/{ppid}/comm', 'r') as f:
            parent_name = f.read().strip()
        print(f"[DIAG]   Parent process (PPID {ppid}): {parent_name}")
        if parent_name == 'systemd':
            print(f"[DIAG]   >>> RUNNING UNDER SYSTEMD <<<")
        else:
            print(f"[DIAG]   >>> MANUAL EXECUTION (via {parent_name}) <<<")
    except Exception as e:
        print(f"[DIAG]   Parent process check error: {e}")
    
    # Check QNN/SNPE library availability
    print(f"\n[DIAG] === QNN/NPU Libraries ===")
    qnn_paths = [
        '/usr/lib/libQnnHtp.so',
        '/usr/lib/libQnnSystem.so', 
        '/usr/lib/rfsa/adsp',
        '/usr/lib/libcdsprpc.so',
    ]
    for lib_path in qnn_paths:
        exists = os.path.exists(lib_path)
        status = "OK" if exists else "MISSING"
        print(f"[DIAG]   {lib_path}: {status}")
    
    print("=" * 70)
    print(" END OF STARTUP DIAGNOSTICS")
    print("=" * 70 + "\n")
    # =========================================================================
    # END DIAGNOSTICS - Original main() code continues below
    # =========================================================================
    
    # Set ADSP library path for HTP/DSP delegate
    os.environ['ADSP_LIBRARY_PATH'] = '/usr/lib/rfsa/adsp'
    print(f"[ENV] ADSP_LIBRARY_PATH={os.environ['ADSP_LIBRARY_PATH']}")
    
    print("\n" + "=" * 70)
    print(" STEP 5: FACE DETECTION + HRNET LANDMARKS + ARCFACE ALIGNMENT")
    print(" Platform: Qualcomm QCS6490 / Adreno 643 / Hexagon 693")
    print("=" * 70)
    print(" Architecture: Three isolated pipelines with H.264 Python bridge")
    print(" HRNet wrapper runs as daemon for NPU-accelerated landmarks")
    print(" Aligned 112x112 faces saved to ALIGNED folder for ArcFace")
    print("=" * 70)
    
    boost_gpu()
    pipeline = AirGapPipeline()
    
    # Flag to prevent multiple signal handling
    signal_received = [False]
    
    def signal_handler(signum, frame):
        if signal_received[0]:
            return  # Ignore subsequent signals
        signal_received[0] = True
        
        print(f"\n[SIGNAL] Received signal {signum}")
        pipeline.stop_event.set()
        
        # Schedule graceful shutdown in main loop context
        if pipeline.loop and pipeline.loop.is_running():
            GLib.idle_add(pipeline.safe_stop)
        else:
            # Loop not running, do direct cleanup
            try:
                pipeline.safe_stop()
            except:
                pass
            restore_gpu()
    
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGHUP, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        pipeline.run()
    except Exception as e:
        print(f"\n[FATAL] {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure cleanup happens
        if not pipeline.shutdown_in_progress:
            try:
                pipeline.safe_stop()
            except:
                pass
        restore_gpu()
    
    # Final garbage collection to help cleanup
    gc.collect()
    
    # Check if restart was requested due to display change
    if hasattr(pipeline, 'restart_requested') and pipeline.restart_requested:
        print("\n[RESTART] Display state changed - signaling for restart...")
        # Write exit code to file for BAT script to read
        try:
            with open('/tmp/step5_exit_code', 'w') as f:
                f.write('42')
        except:
            pass
        
        # Determine exit strategy based on previous mode:
        # NOTE: os._exit() was tested but causes Yocto system reset (QNN/GPU driver issue?)
        # Using sys.exit() with FLUSH_START + background thread should prevent hang.
        # The FLUSH_START unblocks glimagesink streaming thread, and background thread
        # isolates the potentially blocking set_state(NULL) call.
        if hasattr(pipeline, 'headless_mode') and not pipeline.headless_mode:
            print("[RESTART] Was in DISPLAY mode - using sys.exit(42)...")
        else:
            print("[RESTART] Was in HEADLESS mode - using sys.exit(42)...")
        sys.exit(42)
    
    # Check if restart was requested due to RTSP error (connection lost)
    elif hasattr(pipeline, 'rtsp_error_restart') and pipeline.rtsp_error_restart:
        print("\n[RESTART] RTSP connection lost - signaling for restart...")
        # Write exit code to file for BAT script to read
        try:
            with open('/tmp/step5_exit_code', 'w') as f:
                f.write('43')
        except:
            pass
        print("[RESTART] Using sys.exit(43) for RTSP error restart...")
        sys.exit(43)
    
    else:
        # Normal exit - write 0
        try:
            with open('/tmp/step5_exit_code', 'w') as f:
                f.write('0')
        except:
            pass
    
    print("\n[INFO] Done.\n")


if __name__ == '__main__':
    main()
