#!/usr/bin/env python3
"""
Biometric Pool Manager - Adaptive Pattern Management System

Architecture:
- Anchors: 5 static slots per user (backup, no points)
- Dynamic Pool: 25 slots per user (Best 5 + Buffer 20, 100k points economy)
- Input Queue: 20 slots per user (FIFO with random pop)

Economics:
- Zero-Sum: Winner +24 pts, others -1 pt (24 losers)
- Shame Penalty: Anchor wins → remove weakest buffer, bonus to new pattern
- Maintenance: Replace all zeros immediately, collect tax from buffer

Thread-safe: Per-user locks for concurrent multi-face recognition

Anchor Embedding Generation:
- Uses identical landmark extraction logic as pipeline (DARK sub-pixel, eye averaging)
- No Kalman filtering (single-shot inference)
- Generates .emb files on first load if missing
"""

import os
import json
import time
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Set
from threading import Lock
from datetime import datetime
from dataclasses import dataclass
import random

from pool_integrity import atomic_write_json


# ============================================================================
# BATCH VOTING SYSTEM - Collect votes during tracker lifetime, process on lost
# ============================================================================

@dataclass
class VotingEntry:
    """
    Single voting entry collected during tracker lifetime.
    
    Represents one frame where a face was recognized and would have
    triggered economics in the old immediate-voting system.
    """
    timestamp: float
    winner_embedding: np.ndarray  # L2-normalized float32[512]
    score: float
    is_anchor: bool
    frame_metadata: Optional[dict] = None  # Optional debug info


class VotingBuffer:
    """
    Buffer for collecting voting entries per tracker.
    
    Entries are accumulated during tracker lifetime, then sampled
    and processed in batch when tracker disappears.
    
    Shame Penalty Limit:
    - Max 2 Shame penalties per tracker to prevent excessive churn
    """
    
    def __init__(self, tracker_id: int, user_name: str, time_of_day: str):
        self.tracker_id = tracker_id
        self.user_name = user_name
        self.time_of_day = time_of_day
        self.entries: List[VotingEntry] = []
        self.created_at = time.time()
        self.shame_penalty_count = 0  # Track how many Shame penalties executed
    
    def add_entry(self, entry: VotingEntry):
        """Add voting entry to buffer."""
        self.entries.append(entry)
    
    def size(self) -> int:
        """Get number of entries in buffer."""
        return len(self.entries)
    
    def get_duration(self) -> float:
        """Get tracker duration in seconds."""
        if not self.entries:
            return 0.0
        return self.entries[-1].timestamp - self.created_at
    
    def can_apply_shame(self, max_shame_per_tracker: int = 2) -> bool:
        """Check if Shame Penalty can still be applied for this tracker."""
        return self.shame_penalty_count < max_shame_per_tracker
    
    def record_shame(self):
        """Record that a Shame Penalty was applied."""
        self.shame_penalty_count += 1


# ============================================================================
# LANDMARK EXTRACTOR - Single-shot extraction for anchors (no Kalman)
# ============================================================================

class SingleShotLandmarkExtractor:
    """
    Extract 5-point landmarks from HRNet heatmaps - single shot, no filtering.
    
    Uses IDENTICAL logic to FaceLandmarkProcessor but without Kalman filters.
    This ensures embedding consistency between anchors and pipeline detections.
    """
    
    def __init__(self, config: dict):
        """
        Initialize extractor with HRNet config.
        
        Args:
            config: Dict with 'hrnet' section containing landmark_indices
        """
        hrnet_cfg = config.get('hrnet', {})
        self.heatmap_size = hrnet_cfg.get('heatmap_size', 64)
        self.output_scale = hrnet_cfg.get('output_scale', 0.003781577106565237)
        self.output_zero_point = hrnet_cfg.get('output_zero_point', 12)
        self.input_size = hrnet_cfg.get('input_size', 256)
        
        # Landmark indices from config (same as FaceLandmarkProcessor)
        indices = hrnet_cfg.get('landmark_indices', {})
        
        # Eye indices (4 corners each - for geometric center)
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
        
        # Nose - tip only (no averaging)
        self.idx_nose_tip = indices.get('nose_tip', 20)
        
        # Mouth corners
        self.idx_mouth_left = indices.get('mouth_left', 22)
        self.idx_mouth_right = indices.get('mouth_right', 23)
    
    def _extract_point_from_heatmap(self, heatmap: np.ndarray) -> Tuple[float, float, float]:
        """
        Extract point position and confidence from single heatmap using DARK method.
        
        DARK (Distribution-Aware Coordinate Representation):
        - Transforms Gaussian heatmap to parabola via log
        - Uses Taylor expansion (Hessian + Gradient) for sub-pixel refinement
        
        IDENTICAL to FaceLandmarkProcessor._extract_point_from_heatmap()
        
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
            return float(x_i), float(y_i), confidence
        
        # Extract 3x3 patch around peak
        patch = heatmap[y_i-1:y_i+2, x_i-1:x_i+2].astype(np.float64)
        
        # Apply log transform (Gaussian -> Parabola)
        eps = 1e-6
        patch_log = np.log(np.maximum(patch, eps))
        
        # Calculate gradient (first derivative) - central differences
        dx = (patch_log[1, 2] - patch_log[1, 0]) / 2.0
        dy = (patch_log[2, 1] - patch_log[0, 1]) / 2.0
        
        # Calculate Hessian (second derivative matrix)
        dxx = patch_log[1, 2] - 2.0 * patch_log[1, 1] + patch_log[1, 0]
        dyy = patch_log[2, 1] - 2.0 * patch_log[1, 1] + patch_log[0, 1]
        dxy = (patch_log[2, 2] - patch_log[2, 0] - patch_log[0, 2] + patch_log[0, 0]) / 4.0
        
        # Check if Hessian is invertible
        det = dxx * dyy - dxy * dxy
        
        if abs(det) < 1e-6:
            return float(x_i), float(y_i), confidence
        
        # Newton's method: delta = -H^(-1) * G
        inv_det = 1.0 / det
        delta_x = -inv_det * (dyy * dx - dxy * dy)
        delta_y = -inv_det * (-dxy * dx + dxx * dy)
        
        # Clamp to [-0.5, 0.5]
        delta_x = np.clip(delta_x, -0.5, 0.5)
        delta_y = np.clip(delta_y, -0.5, 0.5)
        
        # Final sub-pixel coordinates
        x_refined = float(x_i) + delta_x
        y_refined = float(y_i) + delta_y
        
        return x_refined, y_refined, confidence
    
    def _heatmap_to_image_coords(self, x_hm: float, y_hm: float, 
                                  pad_info: dict) -> Tuple[float, float]:
        """
        Convert heatmap coordinates to original image coordinates.
        
        IDENTICAL to FaceLandmarkProcessor._heatmap_to_crop_coords()
        
        Args:
            x_hm, y_hm: Position in heatmap space (0-64)
            pad_info: Dict with padding info from preprocess_for_hrnet()
            
        Returns:
            (x, y) in original image coordinates
        """
        padded_size = pad_info['padded_size']
        pad_x = pad_info['pad_x']
        pad_y = pad_info['pad_y']
        
        # Step 1: Heatmap (64×64) → 256×256
        x_256 = (x_hm + 0.5) * 256.0 / self.heatmap_size
        y_256 = (y_hm + 0.5) * 256.0 / self.heatmap_size
        
        # Step 2: 256×256 → Padded square (S×S)
        x_padded = x_256 * padded_size / 256.0
        y_padded = y_256 * padded_size / 256.0
        
        # Step 3: Padded square → Original image coords (subtract padding offset)
        x_img = x_padded - pad_x
        y_img = y_padded - pad_y
        
        return x_img, y_img
    
    def extract_landmarks(self, heatmaps_raw: np.ndarray, 
                          pad_info: dict) -> Optional[np.ndarray]:
        """
        Extract 5-point landmarks from HRNet heatmaps.
        
        Uses IDENTICAL logic to FaceLandmarkProcessor:
        - Eyes: geometric center of 4 corners
        - Nose: tip only
        - Mouth: left and right corners
        
        Args:
            heatmaps_raw: Raw uint8 heatmaps [29, 64, 64] from HRNet
            pad_info: Padding info from preprocess_for_hrnet()
            
        Returns:
            landmarks_5: [5, 2] array or None on failure
                Order: [left_eye, right_eye, nose, mouth_left, mouth_right]
        """
        try:
            # Dequantize heatmaps
            heatmaps = self.output_scale * (heatmaps_raw.astype(np.float32) - self.output_zero_point)
            
            landmarks = []
            
            # 1. Left eye - geometric center of 4 corners
            left_eye_points = []
            for idx in self.idx_left_eye:
                x_hm, y_hm, _ = self._extract_point_from_heatmap(heatmaps[idx])
                x_img, y_img = self._heatmap_to_image_coords(x_hm, y_hm, pad_info)
                left_eye_points.append((x_img, y_img))
            
            left_eye_x = np.mean([p[0] for p in left_eye_points])
            left_eye_y = np.mean([p[1] for p in left_eye_points])
            landmarks.append([left_eye_x, left_eye_y])
            
            # 2. Right eye - geometric center of 4 corners
            right_eye_points = []
            for idx in self.idx_right_eye:
                x_hm, y_hm, _ = self._extract_point_from_heatmap(heatmaps[idx])
                x_img, y_img = self._heatmap_to_image_coords(x_hm, y_hm, pad_info)
                right_eye_points.append((x_img, y_img))
            
            right_eye_x = np.mean([p[0] for p in right_eye_points])
            right_eye_y = np.mean([p[1] for p in right_eye_points])
            landmarks.append([right_eye_x, right_eye_y])
            
            # 3. Nose - tip only (no averaging!)
            x_hm, y_hm, _ = self._extract_point_from_heatmap(heatmaps[self.idx_nose_tip])
            nose_x, nose_y = self._heatmap_to_image_coords(x_hm, y_hm, pad_info)
            landmarks.append([nose_x, nose_y])
            
            # 4. Mouth left
            x_hm, y_hm, _ = self._extract_point_from_heatmap(heatmaps[self.idx_mouth_left])
            ml_x, ml_y = self._heatmap_to_image_coords(x_hm, y_hm, pad_info)
            landmarks.append([ml_x, ml_y])
            
            # 5. Mouth right
            x_hm, y_hm, _ = self._extract_point_from_heatmap(heatmaps[self.idx_mouth_right])
            mr_x, mr_y = self._heatmap_to_image_coords(x_hm, y_hm, pad_info)
            landmarks.append([mr_x, mr_y])
            
            return np.array(landmarks, dtype=np.float32)
            
        except Exception as e:
            print(f"[LANDMARK-EXTRACTOR] Error: {e}")
            return None


# ============================================================================
# PATTERN SLOT - Single pattern in Dynamic Pool
# ============================================================================

class PatternSlot:
    """
    Single pattern in Dynamic Pool (25 slots).
    Stores raw crop, aligned face, embedding, and points.
    """
    
    def __init__(self, index: int, pool_dir: Path):
        self.index = index
        self.points = 0
        self.pool_dir = pool_dir
        
        # File paths
        self.raw_path = pool_dir / f"slot_{index:02d}_raw.jpg"
        self.aligned_path = pool_dir / f"slot_{index:02d}_aligned.jpg"
        self.embedding_path = pool_dir / f"slot_{index:02d}.emb"
        
        # Cache
        self.embedding_cache: Optional[np.ndarray] = None
        
        # Metadata
        self.metadata = {}
    
    def load_embedding(self) -> Optional[np.ndarray]:
        """Load embedding from disk or cache."""
        if self.embedding_cache is not None:
            return self.embedding_cache
        
        if self.embedding_path.exists():
            try:
                self.embedding_cache = np.fromfile(self.embedding_path, dtype=np.float32)
                if len(self.embedding_cache) == 512:
                    return self.embedding_cache
            except Exception as e:
                print(f"[SLOT] Error loading embedding {self.embedding_path}: {e}")
        
        return None
    
    def save(self, raw_crop: np.ndarray, aligned_face: np.ndarray, 
             embedding: np.ndarray, metadata: dict, points: int):
        """
        Save pattern to disk.
        
        Args:
            raw_crop: Original face crop (RGB)
            aligned_face: Aligned 112x112 face (RGB)
            embedding: L2-normalized float32[512]
            metadata: Dict with tracker_id, sharpness, pose, etc.
            points: Initial points
        """
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        
        # Save images (high quality)
        raw_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_RGB2BGR)
        aligned_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(self.raw_path), raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.aligned_path), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Save embedding (binary)
        embedding.tofile(self.embedding_path)
        
        # Update state
        self.points = points
        self.metadata = metadata.copy()
        self.embedding_cache = embedding.copy()
    
    def delete(self):
        """Delete pattern files and reset state."""
        for path in [self.raw_path, self.aligned_path, self.embedding_path]:
            if path.exists():
                path.unlink()
        
        self.points = 0
        self.metadata = {}
        self.embedding_cache = None
    
    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            'index': self.index,
            'points': self.points,
            'raw_image': self.raw_path.name,
            'aligned_image': self.aligned_path.name,
            'embedding': self.embedding_path.name,
            'metadata': self.metadata
        }
    
    def from_dict(self, data: dict):
        """Deserialize from dict."""
        self.points = data.get('points', 0)
        self.metadata = data.get('metadata', {})
        # Embedding loaded lazily


# ============================================================================
# ANCHOR SLOT - Static pattern (read-only backup)
# ============================================================================

class AnchorSlot:
    """
    Static anchor pattern (read-only).
    Loaded from existing Anchors/Day or Anchors/Night directory.
    """
    
    def __init__(self, image_path: Path):
        self.image_path = image_path
        self.embedding_path = image_path.with_suffix('.emb')
        self.embedding_cache: Optional[np.ndarray] = None
    
    def load_embedding(self) -> Optional[np.ndarray]:
        """Load embedding from disk or cache."""
        if self.embedding_cache is not None:
            return self.embedding_cache
        
        if self.embedding_path.exists():
            try:
                self.embedding_cache = np.fromfile(self.embedding_path, dtype=np.float32)
                if len(self.embedding_cache) == 512:
                    return self.embedding_cache
            except Exception as e:
                print(f"[ANCHOR] Error loading embedding {self.embedding_path}: {e}")
        
        return None
    
    def has_embedding(self) -> bool:
        """Check if .emb file exists."""
        return self.embedding_path.exists()
    
    def save_embedding(self, embedding: np.ndarray):
        """Save generated embedding to .emb file."""
        embedding.tofile(self.embedding_path)
        self.embedding_cache = embedding.copy()
        print(f"[ANCHOR] Saved embedding: {self.embedding_path}")


# ============================================================================
# QUEUE ENTRY - Single entry in Input Queue
# ============================================================================

class QueueEntry:
    """Entry in Input Queue (waiting for insertion to Dynamic Pool)."""
    
    def __init__(self, entry_id: int, queue_dir: Path):
        self.entry_id = entry_id
        self.queue_dir = queue_dir
        
        self.raw_path = queue_dir / f"entry_{entry_id:02d}_raw.jpg"
        self.aligned_path = queue_dir / f"entry_{entry_id:02d}_aligned.jpg"
        self.embedding_path = queue_dir / f"entry_{entry_id:02d}.emb"
        
        self.metadata = {}
    
    def save(self, raw_crop: np.ndarray, aligned_face: np.ndarray,
             embedding: np.ndarray, metadata: dict):
        """Save entry to disk."""
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        
        # Save images
        raw_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_RGB2BGR)
        aligned_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(self.raw_path), raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.aligned_path), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Save embedding
        embedding.tofile(self.embedding_path)
        
        self.metadata = metadata.copy()
    
    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Load entry from disk."""
        raw_bgr = cv2.imread(str(self.raw_path))
        aligned_bgr = cv2.imread(str(self.aligned_path))
        embedding = np.fromfile(self.embedding_path, dtype=np.float32)
        
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        
        return raw_rgb, aligned_rgb, embedding, self.metadata
    
    def delete(self):
        """Delete entry files."""
        for path in [self.raw_path, self.aligned_path, self.embedding_path]:
            if path.exists():
                path.unlink()
    
    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            'entry_id': self.entry_id,
            'raw_image': self.raw_path.name,
            'aligned_image': self.aligned_path.name,
            'embedding': self.embedding_path.name,
            'metadata': self.metadata
        }
    
    def from_dict(self, data: dict):
        """Deserialize from dict."""
        self.metadata = data.get('metadata', {})


# ============================================================================
# INPUT QUEUE - 20 slots FIFO with random pop
# ============================================================================

class InputQueue:
    """
    Input Queue for calibration-quality faces.
    Max 50 entries, filled during tracker lifetime, flushed when tracker disappears.
    
    Features:
    - Contamination protection: First entry when queue empty must match existing patterns
    - Redundancy protection: Entries too similar to existing patterns are rejected
    - Rate limiting: Max 5 FPS average over sliding 1-second window (PTS-based)
    - Random pop: Entries selected randomly (not FIFO) for diversity
    - Automatic flush: Transferred to Dynamic Pool when tracker disappears
    
    Rate Limiting (PTS-based):
    - Sliding window: 1 second (based on frame PTS, not wall-clock)
    - Max rate: 5 entries per second (average)
    - Dynamic calculation: Uses actual frame timestamps for accurate FPS
    - Prevents queue flooding during long trackers
    - Immune to system time changes or processing delays
    """
    
    def __init__(self, queue_dir: Path, max_size: int = 50):
        self.queue_dir = queue_dir
        self.max_size = max_size
        self.entries: List[QueueEntry] = []
        self.next_entry_id = 0
        
        # Rate limiting: 5 FPS max with 1-second sliding window
        self.rate_limit_fps = 5.0
        self.rate_limit_window = 1.0  # 1 second
        self.add_timestamps: List[float] = []  # Timestamps of recent adds
        
        queue_dir.mkdir(parents=True, exist_ok=True)
    
    def is_full(self) -> bool:
        """Check if queue is full."""
        return len(self.entries) >= self.max_size
    
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return len(self.entries) == 0
    
    def has_space(self) -> bool:
        """Check if queue has space."""
        return len(self.entries) < self.max_size
    
    def size(self) -> int:
        """Get current queue size."""
        return len(self.entries)
    
    def add(self, raw_crop: np.ndarray, aligned_face: np.ndarray,
            embedding: np.ndarray, metadata: dict) -> bool:
        """
        Add entry to queue with rate limiting based on frame PTS.
        
        Rate limit: max 5 FPS average over sliding 1-second window.
        Uses frame timestamp (PTS) instead of wall-clock for accurate FPS calculation.
        This prevents queue flooding during long trackers.
        
        Returns:
            True if added, False if full or rate limited
        """
        if self.is_full():
            return False
        
        # Get frame timestamp from metadata (in nanoseconds)
        frame_pts_ns = metadata.get('timestamp_ns', 0)
        
        if frame_pts_ns == 0:
            # Fallback to wall-clock if PTS not available
            frame_pts_ns = int(time.time() * 1_000_000_000)
        
        # Convert to seconds (float)
        frame_pts_sec = frame_pts_ns / 1_000_000_000.0
        
        # Remove timestamps older than sliding window (1 second before current frame)
        cutoff_pts = frame_pts_sec - self.rate_limit_window
        self.add_timestamps = [t for t in self.add_timestamps if t > cutoff_pts]
        
        # Calculate current FPS over sliding window based on PTS
        if self.add_timestamps:
            window_duration = frame_pts_sec - self.add_timestamps[0]
            current_fps = len(self.add_timestamps) / window_duration if window_duration > 0 else 0
        else:
            current_fps = 0
        
        # Check if adding would exceed rate limit
        if current_fps >= self.rate_limit_fps:
            # Rate limit exceeded - skip this entry (silent)
            return False
        
        # Add entry
        entry = QueueEntry(self.next_entry_id, self.queue_dir)
        entry.save(raw_crop, aligned_face, embedding, metadata)
        
        self.entries.append(entry)
        self.add_timestamps.append(frame_pts_sec)
        self.next_entry_id += 1
        
        return True
    
    def pop_random(self) -> Optional[QueueEntry]:
        """
        Pop random entry from queue.
        
        Returns:
            QueueEntry or None if empty
        """
        if self.is_empty():
            return None
        
        # Random selection from available entries
        entry = random.choice(self.entries)
        self.entries.remove(entry)
        
        return entry
    
    def clear(self):
        """
        Clear all entries from queue.
        Called after flush to Dynamic Pool when tracker disappears.
        """
        # Delete all entry files
        for entry in self.entries:
            entry.delete()
        
        self.entries = []
        self.add_timestamps = []  # Clear rate limiting timestamps
        # Keep next_entry_id for unique naming across sessions
        
        # Also clear state file
        state_path = self.queue_dir / 'queue.json'
        if state_path.exists():
            state_path.unlink()
        
        print(f"[QUEUE] Cleared: {self.queue_dir.name}")
    
    def save_state(self):
        """Save queue state to JSON (atomic write)."""
        state = {
            'next_entry_id': self.next_entry_id,
            'entries': [e.to_dict() for e in self.entries]
        }
        
        state_path = self.queue_dir / 'queue.json'
        atomic_write_json(state_path, state)
    
    def load_state(self):
        """Load queue state from JSON."""
        state_path = self.queue_dir / 'queue.json'
        
        if not state_path.exists():
            return
        
        try:
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            self.next_entry_id = state.get('next_entry_id', 0)
            
            # Reconstruct entries
            self.entries = []
            for entry_data in state.get('entries', []):
                entry_id = entry_data['entry_id']
                entry = QueueEntry(entry_id, self.queue_dir)
                entry.from_dict(entry_data)
                
                # Verify files exist
                if entry.raw_path.exists():
                    self.entries.append(entry)
        
        except Exception as e:
            print(f"[QUEUE] Error loading state: {e}")


# ============================================================================
# ANCHOR POOL - 5 static slots (read-only backup)
# ============================================================================

class AnchorPool:
    """
    Anchor Pool - static backup patterns (read-only).
    Loaded from existing Anchors/Day or Anchors/Night directory.
    
    Generates embeddings on first load if .emb files are missing.
    """
    
    def __init__(self, anchor_dir: Path):
        self.anchor_dir = anchor_dir
        self.slots: List[AnchorSlot] = []
    
    def load_from_disk(self):
        """Load anchors from disk (images only, embeddings generated later)."""
        if not self.anchor_dir.exists():
            return
        
        # Find all JPG files
        image_files = sorted(self.anchor_dir.glob('*.jpg'))
        
        for img_path in image_files[:5]:  # Max 5 anchors
            slot = AnchorSlot(img_path)
            self.slots.append(slot)
        
        if self.slots:
            print(f"[ANCHOR] Found {len(self.slots)} anchor images in {self.anchor_dir}")
    
    def get_embeddings(self) -> List[np.ndarray]:
        """Get all anchor embeddings."""
        embeddings = []
        for slot in self.slots:
            emb = slot.load_embedding()
            if emb is not None:
                embeddings.append(emb)
        return embeddings
    
    def get_slots_needing_embedding(self) -> List[AnchorSlot]:
        """Get slots that don't have .emb files yet."""
        return [slot for slot in self.slots if not slot.has_embedding()]


# ============================================================================
# DYNAMIC POOL - 25 slots (Best 5 + Buffer 20) with economics
# ============================================================================

class DynamicPool:
    """
    Dynamic Pool - 25 slots with 100k points economy.
    
    Tiers:
    - Best (Top 5): Protected from tax
    - Buffer (Bottom 20): Payers, rotation zone
    
    Economics:
    - Zero-Sum: Winner +24, losers -1
    - Shame Penalty: Remove weakest buffer
    - Maintenance: Replace zeros with tax from buffer
    """
    
    def __init__(self, pool_dir: Path, total_points: int = 100000, 
                 max_cap: int = 10000):
        self.pool_dir = pool_dir
        self.TOTAL_POINTS = total_points
        self.MAX_CAP = max_cap
        self.POOL_SIZE = 25
        self.BEST_SIZE = 5
        
        # Initialize slots
        self.slots: List[PatternSlot] = []
        for i in range(self.POOL_SIZE):
            self.slots.append(PatternSlot(i, pool_dir))
        
        # Track slots modified since last query (for integrity manager)
        self._changed_slots: Set[int] = set()
        
        pool_dir.mkdir(parents=True, exist_ok=True)
    
    def get_total_points(self) -> int:
        """Calculate total points in pool."""
        return sum(slot.points for slot in self.slots)
    
    def get_best_tier(self) -> List[PatternSlot]:
        """Get Top 5 patterns (Best tier)."""
        sorted_slots = sorted(self.slots, key=lambda s: s.points, reverse=True)
        return sorted_slots[:self.BEST_SIZE]
    
    def get_buffer_tier(self) -> List[PatternSlot]:
        """Get Bottom 20 patterns (Buffer tier)."""
        sorted_slots = sorted(self.slots, key=lambda s: s.points, reverse=True)
        return sorted_slots[self.BEST_SIZE:]
    
    def find_zeros(self) -> List[int]:
        """Find all slots with 0 points."""
        return [i for i, slot in enumerate(self.slots) if slot.points == 0]
    
    def find_first_zero(self) -> Optional[int]:
        """Find first slot with 0 points."""
        zeros = self.find_zeros()
        return zeros[0] if zeros else None
    
    def apply_zero_sum(self, winner_idx: int, reward: int = 24):
        """
        Apply Zero-Sum economics.
        
        Winner gains points (capped at MAX_CAP).
        Losers lose points ONLY if winner actually gained points.
        
        This maintains total sum stability when winner is at cap:
        - If winner capped: +0 for winner, -0 for losers → total unchanged
        - If winner not capped: +reward for winner, -reward total for losers → total unchanged
        """
        # Calculate actual gain for winner (respecting cap)
        old_points = self.slots[winner_idx].points
        new_points = min(old_points + reward, self.MAX_CAP)
        actual_gain = new_points - old_points
        
        # Update winner
        self.slots[winner_idx].points = new_points
        
        # Losers lose points proportionally to winner's actual gain
        if actual_gain > 0:
            # Calculate how much each loser should lose
            num_losers = sum(1 for i, slot in enumerate(self.slots) 
                           if i != winner_idx and slot.points > 0)
            
            if num_losers > 0:
                penalty_per_loser = actual_gain // num_losers
                remainder = actual_gain % num_losers
                
                # Distribute penalty (weakest losers get +1 from remainder)
                losers_sorted = [(i, slot) for i, slot in enumerate(self.slots) 
                                if i != winner_idx and slot.points > 0]
                losers_sorted.sort(key=lambda x: x[1].points)  # Sort by points (weakest first)
                
                for idx, (i, slot) in enumerate(losers_sorted):
                    penalty = penalty_per_loser + (1 if idx < remainder else 0)
                    slot.points = max(0, slot.points - penalty)
    
    def apply_shame_penalty(self) -> int:
        """
        Apply Shame Penalty - remove weakest from buffer.
        
        Returns:
            Points from removed pattern (bonus for new pattern)
        """
        buffer = self.get_buffer_tier()
        
        # Find weakest (lowest points > 0)
        alive_buffer = [s for s in buffer if s.points > 0]
        if not alive_buffer:
            return 0
        
        weakest = min(alive_buffer, key=lambda s: s.points)
        bonus_points = weakest.points
        
        # Remove pattern
        weakest.delete()
        
        # Track change for integrity manager
        self._changed_slots.add(weakest.index)
        
        print(f"[SHAME] Removed slot {weakest.index} ({bonus_points} pts)")
        
        return bonus_points
    
    def calculate_buffer_average(self) -> int:
        """Calculate average points of buffer (20 slots, including zeros)."""
        buffer = self.get_buffer_tier()
        total = sum(s.points for s in buffer)
        return total // 20
    
    def replace_pattern(self, slot_idx: int, entry: QueueEntry, points: int):
        """
        Replace pattern at slot_idx with new entry.
        """
        # Load entry data
        raw_crop, aligned_face, embedding, metadata = entry.load()
        
        # Save to slot
        self.slots[slot_idx].save(
            raw_crop, aligned_face, embedding, metadata, points
        )
        
        # Track change for integrity manager
        self._changed_slots.add(slot_idx)
        
        # Delete entry from queue
        entry.delete()
        
        print(f"[REPLACE] Slot {slot_idx} <- entry {entry.entry_id} ({points} pts)")
    
    def maintenance(self, input_queue: InputQueue) -> int:
        """
        Maintenance cycle - replace all zeros.
        
        Modes:
        - Filling (total < 100k): Give max cap or remaining
        - Replacement (total = 100k): Average + tax from buffer
        
        Returns:
            Number of replacements made
        """
        zero_indices = self.find_zeros()
        
        if not zero_indices:
            return 0
        
        replacements = 0
        
        for zero_idx in zero_indices:
            if input_queue.is_empty():
                break
            
            total = self.get_total_points()
            
            if total < self.TOTAL_POINTS:
                # FILLING MODE
                available = self.TOTAL_POINTS - total
                new_points = min(self.MAX_CAP, available)
                
                print(f"[MAINTENANCE] Filling: slot {zero_idx} <- {new_points} pts")
            else:
                # REPLACEMENT MODE
                buffer = self.get_buffer_tier()
                avg_points = self.calculate_buffer_average()
                
                # Collect tax from 19 alive payers in buffer
                payers = [s for s in buffer if s.points > 0 and s.index != zero_idx]
                
                if len(payers) < 19:
                    print(f"[MAINTENANCE] WARNING: Only {len(payers)} payers available")
                
                tax_per_payer = avg_points // 19 if len(payers) >= 19 else avg_points // max(len(payers), 1)
                remainder = avg_points % 19 if len(payers) >= 19 else 0
                
                # Sort payers by points (weakest first for remainder)
                payers_sorted = sorted(payers, key=lambda s: s.points)
                
                # Collect tax
                for i, payer in enumerate(payers_sorted[:19]):
                    tax_amount = tax_per_payer + (1 if i < remainder else 0)
                    payer.points -= tax_amount
                    if payer.points < 0:
                        payer.points = 0
                
                new_points = avg_points
                
                print(f"[MAINTENANCE] Replacement: slot {zero_idx} <- {new_points} pts (tax from {len(payers)} payers)")
            
            # Insert new pattern
            entry = input_queue.pop_random()
            if entry:
                self.replace_pattern(zero_idx, entry, new_points)
                replacements += 1
        
        return replacements
    
    def find_pattern_by_embedding(self, target_embedding: np.ndarray) -> Optional[int]:
        """
        Find pattern index by embedding similarity.
        Used to identify winner in Zero-Sum.
        """
        best_score = -1.0
        best_idx = None
        
        for i, slot in enumerate(self.slots):
            if slot.points > 0:
                emb = slot.load_embedding()
                if emb is not None:
                    score = float(np.dot(target_embedding, emb))
                    if score > best_score:
                        best_score = score
                        best_idx = i
        
        return best_idx
    
    def save_state(self):
        """Save pool state to JSON (atomic write)."""
        state = {
            'total_points': self.get_total_points(),
            'last_maintenance': datetime.now().isoformat(),
            'slots': [slot.to_dict() for slot in self.slots]
        }
        
        state_path = self.pool_dir / 'pool.json'
        atomic_write_json(state_path, state)
    
    def get_and_clear_changed_slots(self) -> Set[int]:
        """
        Get set of slot indices that changed since last call, then clear.
        
        Used by step5.py to notify integrity manager which slots need
        checksum recalculation.
        
        Returns:
            Set of changed slot indices (may be empty)
        """
        changed = self._changed_slots.copy()
        self._changed_slots.clear()
        return changed
    
    def load_state(self):
        """Load pool state from JSON."""
        state_path = self.pool_dir / 'pool.json'
        
        if not state_path.exists():
            return
        
        try:
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            # Reconstruct slots
            for slot_data in state.get('slots', []):
                idx = slot_data['index']
                if 0 <= idx < self.POOL_SIZE:
                    self.slots[idx].from_dict(slot_data)
            
            print(f"[POOL] Loaded state: {self.get_total_points()} pts")
        
        except Exception as e:
            print(f"[POOL] Error loading state: {e}")


# ============================================================================
# USER POOL - Per-user manager (Day + Night)
# ============================================================================

class UserPool:
    """
    Per-user pool manager.
    Manages Day/Night variants of Dynamic Pool, Anchors, and Queues.
    """
    
    def __init__(self, user_name: str, base_dir: Path, config: dict):
        self.user_name = user_name
        self.base_dir = base_dir / user_name
        self.config = config
        self.lock = Lock()
        
        # Dynamic Pools (25 slots each)
        self.day_dynamic = DynamicPool(
            self.base_dir / 'Dynamic' / 'Day',
            total_points=config.get('total_points', 100000),
            max_cap=config.get('max_points_per_pattern', 10000)
        )
        self.night_dynamic = DynamicPool(
            self.base_dir / 'Dynamic' / 'Night',
            total_points=config.get('total_points', 100000),
            max_cap=config.get('max_points_per_pattern', 10000)
        )
        
        # Anchor Pools (5 slots each, read-only)
        self.day_anchors = AnchorPool(self.base_dir / 'Anchors' / 'Day')
        self.night_anchors = AnchorPool(self.base_dir / 'Anchors' / 'Night')
        
        # Input Queues (20 slots each)
        queue_size = config.get('queue_size', 20)
        self.day_queue = InputQueue(self.base_dir / 'Queue' / 'Day', queue_size)
        self.night_queue = InputQueue(self.base_dir / 'Queue' / 'Night', queue_size)
    
    def load_from_disk(self):
        """Load all pools from disk."""
        # Load anchors
        self.day_anchors.load_from_disk()
        self.night_anchors.load_from_disk()
        
        # Load dynamic pools
        self.day_dynamic.load_state()
        self.night_dynamic.load_state()
        
        # Load queues
        self.day_queue.load_state()
        self.night_queue.load_state()
        
        print(f"[USER] Loaded {self.user_name}: "
              f"Day={self.day_dynamic.get_total_points()}pts/{len(self.day_anchors.slots)}anc, "
              f"Night={self.night_dynamic.get_total_points()}pts/{len(self.night_anchors.slots)}anc")
    
    def save_state(self):
        """Save all pools to disk."""
        self.day_dynamic.save_state()
        self.night_dynamic.save_state()
        self.day_queue.save_state()
        self.night_queue.save_state()
    
    def get_and_clear_changed_slots(self, time_of_day: str) -> Set[int]:
        """
        Get changed slot indices for specified pool and clear tracking.
        
        Args:
            time_of_day: 'day' or 'night'
            
        Returns:
            Set of changed slot indices
        """
        if time_of_day == 'day':
            return self.day_dynamic.get_and_clear_changed_slots()
        else:
            return self.night_dynamic.get_and_clear_changed_slots()
    
    def process_win(self, is_anchor: bool, time_of_day: str, 
                    winner_embedding: Optional[np.ndarray] = None):
        """
        Process recognition win (Zero-Sum or Shame).
        
        Args:
            is_anchor: True if anchor won
            time_of_day: 'day' or 'night'
            winner_embedding: Winner embedding (for Zero-Sum only)
        """
        # Select pools
        if time_of_day == 'day':
            dynamic = self.day_dynamic
            queue = self.day_queue
        else:
            dynamic = self.night_dynamic
            queue = self.night_queue
        
        if is_anchor:
            # === SHAME PENALTY ===
            # Remove weakest pattern from buffer (returns its points as bonus)
            bonus_points = dynamic.apply_shame_penalty()
            
            # Instant insert new pattern from queue
            if not queue.is_empty():
                entry = queue.pop_random()
                
                # Find empty slot (created by shame penalty or pre-existing zero)
                empty_idx = dynamic.find_first_zero()
                if empty_idx is not None:
                    # Calculate points using same logic as maintenance()
                    total_pts = dynamic.get_total_points()
                    
                    if total_pts < dynamic.TOTAL_POINTS:
                        # FILLING MODE
                        # Calculate minimum safe points to avoid instant re-shame
                        # Find second weakest slot to ensure new pattern is not immediately weakest
                        non_zero_slots = [s for s in dynamic.slots if s.points > 0]
                        if len(non_zero_slots) >= 2:
                            sorted_slots = sorted(non_zero_slots, key=lambda s: s.points)
                            second_weakest_points = sorted_slots[1].points
                            SAFETY_BUFFER = 500  # Extra points to ensure stability
                            min_safe_points = second_weakest_points + SAFETY_BUFFER
                        else:
                            min_safe_points = 0
                        
                        # Available includes bonus (slot was zeroed by apply_shame_penalty)
                        available = dynamic.TOTAL_POINTS - total_pts
                        
                        # Give max of (available + bonus) or min_safe_points
                        # This ensures new pattern won't be instantly weakest
                        desired_points = max(available, min_safe_points)
                        new_points = min(dynamic.MAX_CAP, desired_points)
                        
                        # CRITICAL: If we need more than available, this violates sum constraint
                        # In this case, we MUST steal from other slots to maintain 100k total
                        if new_points > available:
                            # Need to collect (new_points - available) from other slots
                            tax_needed = new_points - available
                            
                            # Collect from buffer tier (excluding new slot)
                            buffer = dynamic.get_buffer_tier()
                            payers = [s for s in buffer if s.points > 0 and s.index != empty_idx]
                            
                            if len(payers) > 0:
                                tax_per_payer = tax_needed // len(payers)
                                remainder = tax_needed % len(payers)
                                
                                # Sort by points (weakest pays extra remainder)
                                payers_sorted = sorted(payers, key=lambda s: s.points)
                                
                                # Collect tax
                                for i, payer in enumerate(payers_sorted):
                                    tax_amount = tax_per_payer + (1 if i < remainder else 0)
                                    payer.points = max(0, payer.points - tax_amount)
                                
                                print(f"[SHAME] Filling + Tax: slot {empty_idx} <- {new_points} pts "
                                      f"(available={available}, min_safe={min_safe_points}, tax={tax_needed})")
                            else:
                                # No payers available, cap at available
                                new_points = available
                                print(f"[SHAME] Filling: slot {empty_idx} <- {new_points} pts "
                                      f"(available={available}, no payers for extra)")
                        else:
                            print(f"[SHAME] Filling: slot {empty_idx} <- {new_points} pts "
                                  f"(available={available}, min_safe={min_safe_points})")
                    else:
                        # REPLACEMENT MODE - collect tax from buffer, give average + bonus
                        # Here we need to collect tax because sum is already at 100k
                        buffer = dynamic.get_buffer_tier()
                        avg_points = dynamic.calculate_buffer_average()
                        
                        # Collect tax from alive payers in buffer (excluding new slot)
                        payers = [s for s in buffer if s.points > 0 and s.index != empty_idx]
                        
                        if len(payers) > 0:
                            tax_per_payer = avg_points // len(payers)
                            remainder = avg_points % len(payers)
                            
                            # Sort payers by points (weakest first for remainder)
                            payers_sorted = sorted(payers, key=lambda s: s.points)
                            
                            # Collect tax
                            for i, payer in enumerate(payers_sorted):
                                tax_amount = tax_per_payer + (1 if i < remainder else 0)
                                payer.points = max(0, payer.points - tax_amount)
                        
                        # New pattern gets average + bonus (shame reward)
                        # This is correct because: -bonus (removed) -avg (tax) +(avg+bonus) = 0
                        new_points = min(avg_points + bonus_points, dynamic.MAX_CAP)
                        print(f"[SHAME] Replacement: slot {empty_idx} <- {new_points} pts (avg {avg_points} + bonus {bonus_points})")
                    
                    dynamic.replace_pattern(empty_idx, entry, new_points)
        else:
            # === ZERO-SUM ===
            if winner_embedding is not None:
                winner_idx = dynamic.find_pattern_by_embedding(winner_embedding)
                if winner_idx is not None:
                    reward = self.config.get('win_reward', 24)
                    dynamic.apply_zero_sum(winner_idx, reward)
                    print(f"[ZERO-SUM] Slot {winner_idx} +{reward} pts")
        
        # === MAINTENANCE ===
        # Fill any remaining zero slots (handles case when multiple zeros exist)
        replacements = dynamic.maintenance(queue)
        if replacements > 0:
            print(f"[MAINTENANCE] Replaced {replacements} additional zeros")
        
        # Save state
        self.save_state()
    
    def flush_queue(self, time_of_day: str) -> int:
        """
        Flush queue to Dynamic Pool when tracker disappears.
        
        Uses maintenance() which correctly handles both modes:
        - FILLING: when total_points < 100k, gives from available pool
        - REPLACEMENT: when total_points = 100k, collects tax from buffer and gives average
        
        Args:
            time_of_day: 'day' or 'night'
            
        Returns:
            Number of entries transferred to Dynamic Pool
        """
        if time_of_day == 'day':
            dynamic = self.day_dynamic
            queue = self.day_queue
        else:
            dynamic = self.night_dynamic
            queue = self.night_queue
        
        if queue.is_empty():
            return 0
        
        queue_size_before = queue.size()
        print(f"[FLUSH] Starting flush for {self.user_name}/{time_of_day}: {queue_size_before} entries in queue")
        
        # Use maintenance() which handles FILLING/REPLACEMENT with proper tax logic
        transferred = dynamic.maintenance(queue)
        
        # Clear remaining queue entries (those that didn't fit - no more zero slots)
        remaining = queue.size()
        if remaining > 0:
            print(f"[FLUSH] Discarding {remaining} entries (no more empty slots)")
        queue.clear()
        
        # Save state
        self.save_state()
        
        print(f"[FLUSH] Completed: {transferred} transferred to Dynamic Pool")
        return transferred
    
    def get_anchors_needing_embedding(self) -> List[Tuple[str, AnchorSlot]]:
        """Get all anchor slots that need embedding generation."""
        result = []
        for slot in self.day_anchors.get_slots_needing_embedding():
            result.append(('Day', slot))
        for slot in self.night_anchors.get_slots_needing_embedding():
            result.append(('Night', slot))
        return result


# ============================================================================
# BIOMETRIC POOL MANAGER - Main facade
# ============================================================================

class BiometricPoolManager:
    """
    Main facade for Biometric Pool Management System.
    
    Replaces AnchorManager + BiometricMatcher + CalibrationCaptureManager.
    
    Features:
    - Global matching (all users, all pools)
    - Per-user economics (Zero-Sum, Shame, Maintenance)
    - Thread-safe concurrent recognition
    - Automatic anchor embedding generation
    """
    
    def __init__(self, base_dir: str, config: dict):
        self.base_dir = Path(base_dir)
        self.config = config.get('biometric_pool', {})
        self.full_config = config  # Keep full config for landmark extractor
        self.users: Dict[str, UserPool] = {}
        self.global_lock = Lock()
        
        # Thresholds
        self.threshold_day = self.config.get('threshold_day', 0.50)
        self.threshold_night = self.config.get('threshold_night', 0.45)
        self.threshold_twilight = self.config.get('threshold_twilight', 0.47)
        self.similarity_threshold_queue = self.config.get('similarity_threshold_queue', 0.90)
        
        # Calibration quality thresholds (for add_to_queue)
        self.quality_day = self.config.get('day', {})
        self.quality_night = self.config.get('night', {})
        self.max_yaw_deg = self.config.get('max_yaw_deg', 7.0)
        self.max_pitch_deg = self.config.get('max_pitch_deg', 10.0)
        
        # Landmark extractor for anchor embedding generation
        self.landmark_extractor: Optional[SingleShotLandmarkExtractor] = None
        
        # ArcFace reference points (for alignment)
        arcface_cfg = config.get('arcface', {})
        ref_points = arcface_cfg.get('reference_points', {})
        self.arcface_ref = np.array([
            ref_points.get('left_eye', [38.2946, 51.6963]),
            ref_points.get('right_eye', [73.5318, 51.5014]),
            ref_points.get('nose', [56.0252, 71.7366]),
            ref_points.get('mouth_left', [41.5493, 92.3655]),
            ref_points.get('mouth_right', [70.7299, 92.2041])
        ], dtype=np.float32)
        
        self.arcface_size = arcface_cfg.get('output_size', 112)
        
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Batch Voting System
        self.voting_buffers: Dict[int, VotingBuffer] = {}  # {tracker_id: buffer}
        batch_voting_cfg = self.config.get('batch_voting', {})
        self.batch_voting_enabled = batch_voting_cfg.get('enabled', True)
        self.max_votes_per_tracker = batch_voting_cfg.get('max_votes_per_tracker', 100)
        self.sampling_strategy = batch_voting_cfg.get('sampling_strategy', 'random_uniform')
        
        # Statistics
        self.total_matches = 0
        self.total_comparisons = 0
    
    def load_all_users(self):
        """Load all existing users from disk."""
        if not self.base_dir.exists():
            return
        
        # Find all user directories
        for user_dir in self.base_dir.iterdir():
            if user_dir.is_dir():
                user_name = user_dir.name
                user_pool = UserPool(user_name, self.base_dir, self.config)
                user_pool.load_from_disk()
                self.users[user_name] = user_pool
        
        print(f"[POOL_MANAGER] Loaded {len(self.users)} users")
    
    def generate_missing_anchor_embeddings(self, hrnet_inference, arcface_inference):
        """
        Generate embeddings for anchors that don't have .emb files.
        
        Uses IDENTICAL landmark extraction logic to pipeline:
        - DARK sub-pixel refinement
        - Eye center = average of 4 corners
        - Same ArcFace alignment
        
        Retry mechanism:
        - First pass: try all anchors, collect failures (model may not be ready)
        - Retry pass: after processing others, retry failed anchors once
        - If retry fails, mark as permanently failed
        
        Args:
            hrnet_inference: HRNetInference instance
            arcface_inference: ArcFaceInference instance
        """
        if hrnet_inference is None or arcface_inference is None:
            print("[POOL_MANAGER] WARNING: Cannot generate embeddings - HRNet or ArcFace not available")
            return
        
        # Initialize landmark extractor
        if self.landmark_extractor is None:
            self.landmark_extractor = SingleShotLandmarkExtractor(self.full_config)
        
        total_generated = 0
        total_failed = 0
        
        # Collect anchors that fail on first attempt for retry
        failed_anchors = []  # List of (user_name, time_folder, anchor_slot)
        
        # FIRST PASS: Try all anchors
        for user_name, user_pool in self.users.items():
            anchors_to_process = user_pool.get_anchors_needing_embedding()
            
            for time_folder, anchor_slot in anchors_to_process:
                embedding = self._generate_anchor_embedding(
                    anchor_slot.image_path,
                    hrnet_inference,
                    arcface_inference
                )
                
                if embedding is not None:
                    anchor_slot.save_embedding(embedding)
                    total_generated += 1
                    print(f"[POOL_MANAGER] Generated embedding for {user_name}/{time_folder}/{anchor_slot.image_path.name}")
                else:
                    # Collect for retry - model might not be ready yet
                    failed_anchors.append((user_name, time_folder, anchor_slot))
                    print(f"[POOL_MANAGER] DEFERRED (1st attempt) for {user_name}/{time_folder}/{anchor_slot.image_path.name}")
        
        # RETRY PASS: Retry failed anchors (model should be warmed up now)
        if failed_anchors:
            print(f"[POOL_MANAGER] Retrying {len(failed_anchors)} failed anchor(s)...")
            
            for user_name, time_folder, anchor_slot in failed_anchors:
                embedding = self._generate_anchor_embedding(
                    anchor_slot.image_path,
                    hrnet_inference,
                    arcface_inference
                )
                
                if embedding is not None:
                    anchor_slot.save_embedding(embedding)
                    total_generated += 1
                    print(f"[POOL_MANAGER] Generated embedding (retry) for {user_name}/{time_folder}/{anchor_slot.image_path.name}")
                else:
                    total_failed += 1
                    print(f"[POOL_MANAGER] FAILED (2nd attempt) for {user_name}/{time_folder}/{anchor_slot.image_path.name}")
        
        if total_generated > 0 or total_failed > 0:
            print(f"[POOL_MANAGER] Anchor embeddings: generated={total_generated}, failed={total_failed}")
    
    def _generate_anchor_embedding(self, image_path: Path, 
                                    hrnet_inference, arcface_inference) -> Optional[np.ndarray]:
        """
        Generate embedding for single anchor image.
        
        Pipeline:
        1. Load image
        2. Preprocess for HRNet (pad to square, resize to 256x256)
        3. Run HRNet inference
        4. Extract 5 landmarks (IDENTICAL to pipeline)
        5. Align face to 112x112
        6. Run ArcFace inference
        
        Returns:
            L2-normalized embedding float32[512] or None on failure
        """
        try:
            # Load image
            img_bgr = cv2.imread(str(image_path))
            if img_bgr is None:
                print(f"[ANCHOR-GEN] Failed to load: {image_path}")
                return None
            
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            # Preprocess for HRNet (same as step5.preprocess_for_hrnet)
            padded_size = max(h, w)
            pad_x = (padded_size - w) // 2
            pad_y = (padded_size - h) // 2
            
            if h != w:
                padded = np.zeros((padded_size, padded_size, 3), dtype=np.uint8)
                padded[pad_y:pad_y+h, pad_x:pad_x+w] = img_rgb
            else:
                padded = img_rgb
            
            hrnet_input_size = self.full_config.get('hrnet', {}).get('input_size', 256)
            img_256 = cv2.resize(padded, (hrnet_input_size, hrnet_input_size), 
                                interpolation=cv2.INTER_LINEAR)
            
            pad_info = {
                'original_h': h,
                'original_w': w,
                'padded_size': padded_size,
                'pad_x': pad_x,
                'pad_y': pad_y
            }
            
            # Run HRNet
            heatmaps = hrnet_inference.infer(img_256)
            if heatmaps is None:
                print(f"[ANCHOR-GEN] HRNet failed: {image_path}")
                return None
            
            # Extract landmarks (IDENTICAL to pipeline)
            landmarks_5 = self.landmark_extractor.extract_landmarks(heatmaps, pad_info)
            if landmarks_5 is None:
                print(f"[ANCHOR-GEN] Landmark extraction failed: {image_path}")
                return None
            
            # Align face
            tform, _ = cv2.estimateAffinePartial2D(landmarks_5, self.arcface_ref, method=cv2.LMEDS)
            if tform is None:
                print(f"[ANCHOR-GEN] Alignment failed: {image_path}")
                return None
            
            aligned_face = cv2.warpAffine(
                img_rgb, tform,
                (self.arcface_size, self.arcface_size),
                flags=cv2.INTER_LINEAR
            )
            
            # DEBUG: Save aligned face to aligned/ subfolder
            try:
                aligned_dir = image_path.parent / 'aligned'
                aligned_dir.mkdir(exist_ok=True)
                aligned_path = aligned_dir / f"{image_path.stem}_aligned.jpg"
                aligned_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(aligned_path), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(f"[ANCHOR-GEN] Saved aligned: {aligned_path}")
            except Exception as e:
                print(f"[ANCHOR-GEN] Failed to save aligned: {e}")
            
            # Get embedding
            embedding = arcface_inference.infer(aligned_face)
            if embedding is None:
                print(f"[ANCHOR-GEN] ArcFace failed: {image_path}")
                return None
            
            return embedding
            
        except Exception as e:
            print(f"[ANCHOR-GEN] Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def match(self, embedding: np.ndarray, time_of_day: str) -> Tuple[Optional[str], float, bool]:
        """
        Global matching - compare against all users, all pools.
        
        Args:
            embedding: L2-normalized float32[512]
            time_of_day: 'day', 'night', or 'twilight'
        
        Returns:
            (user_name, score, is_anchor) or (None, best_score, False) if no match
        """
        # Select threshold
        if time_of_day == 'day':
            threshold = self.threshold_day
        elif time_of_day == 'night':
            threshold = self.threshold_night
        else:  # twilight
            threshold = self.threshold_twilight
        
        best_score = -1.0
        best_user = None
        is_anchor = False
        
        # Match against all users
        for user_name, user_pool in self.users.items():
            # Select pools based on time_of_day
            if time_of_day == 'day':
                dynamic_pools = [user_pool.day_dynamic]
                anchor_pools = [user_pool.day_anchors]
            elif time_of_day == 'night':
                dynamic_pools = [user_pool.night_dynamic]
                anchor_pools = [user_pool.night_anchors]
            else:  # twilight - compare to both Day AND Night
                dynamic_pools = [user_pool.day_dynamic, user_pool.night_dynamic]
                anchor_pools = [user_pool.day_anchors, user_pool.night_anchors]
            
            # Match against Dynamic Pools
            for dynamic in dynamic_pools:
                for slot in dynamic.slots:
                    if slot.points > 0:  # Only alive patterns
                        emb = slot.load_embedding()
                        if emb is not None:
                            score = float(np.dot(embedding, emb))
                            self.total_comparisons += 1
                            if score > best_score:
                                best_score = score
                                best_user = user_name
                                is_anchor = False
            
            # Match against Anchors
            for anchors in anchor_pools:
                for anchor_slot in anchors.slots:
                    emb = anchor_slot.load_embedding()
                    if emb is not None:
                        score = float(np.dot(embedding, emb))
                        self.total_comparisons += 1
                        if score > best_score:
                            best_score = score
                            best_user = user_name
                            is_anchor = True
        
        # Check threshold
        if best_score >= threshold:
            self.total_matches += 1
            print(f"[POOL] MATCH: {best_user} score={best_score:.3f} >= {threshold:.2f} ({time_of_day}, anchor={is_anchor})")
            return best_user, best_score, is_anchor
        else:
            print(f"[POOL] NO MATCH: best_score={best_score:.3f} < threshold={threshold:.2f} ({time_of_day})")
            return None, best_score, False
    
    def process_recognition(self, user: str, score: float, is_anchor: bool,
                           time_of_day: str, winner_embedding: Optional[np.ndarray] = None):
        """
        Process recognition win - economics and maintenance.
        
        Args:
            user: Recognized user name
            score: Similarity score
            is_anchor: True if anchor won
            time_of_day: 'day', 'night', or 'twilight'
            winner_embedding: Winner embedding (for Zero-Sum)
        """
        user_pool = self.users.get(user)
        if not user_pool:
            print(f"[POOL_MANAGER] WARNING: User {user} not found")
            return
        
        # Per-user lock for economics
        with user_pool.lock:
            # For twilight, use day pools for economics (twilight is uncertain)
            actual_time = 'day' if time_of_day == 'twilight' else time_of_day
            
            user_pool.process_win(is_anchor, actual_time, winner_embedding)
    
    def add_voting_entry(self, tracker_id: int, user: str, winner_embedding: np.ndarray,
                        score: float, is_anchor: bool, time_of_day: str,
                        metadata: Optional[dict] = None):
        """
        Add voting entry to tracker's buffer (batch voting system).
        
        This replaces immediate economics processing. Entries are collected
        during tracker lifetime and processed in batch when tracker disappears.
        
        Args:
            tracker_id: Tracker ID
            user: Recognized user name
            winner_embedding: Winner embedding L2-normalized float32[512]
            score: Similarity score
            is_anchor: True if anchor won
            time_of_day: 'day', 'night', or 'twilight'
            metadata: Optional frame metadata for debugging
        """
        if not self.batch_voting_enabled:
            # Fallback to immediate voting (old behavior)
            self.process_recognition(user, score, is_anchor, time_of_day, winner_embedding)
            return
        
        # Get or create voting buffer for this tracker
        if tracker_id not in self.voting_buffers:
            self.voting_buffers[tracker_id] = VotingBuffer(
                tracker_id=tracker_id,
                user_name=user,
                time_of_day=time_of_day
            )
        
        buffer = self.voting_buffers[tracker_id]
        
        # Create and add entry
        entry = VotingEntry(
            timestamp=time.time(),
            winner_embedding=winner_embedding,
            score=score,
            is_anchor=is_anchor,
            frame_metadata=metadata
        )
        
        buffer.add_entry(entry)
        
        # Log every 100 entries
        if buffer.size() % 100 == 0:
            print(f"[VOTE-BUFFER] Tracker {tracker_id} ({user}/{time_of_day}): {buffer.size()} entries")
    
    def select_voting_sample(self, entries: List[VotingEntry], max_votes: int) -> List[VotingEntry]:
        """
        Select sample of entries for batch voting.
        
        Strategy: Random uniform sampling (every frame has equal chance)
        
        Args:
            entries: All voting entries from tracker
            max_votes: Maximum number of votes to select
            
        Returns:
            List of selected entries (sorted by timestamp)
        """
        if len(entries) <= max_votes:
            # All entries fit within limit
            return entries
        
        # Random sample without replacement
        sampled = random.sample(entries, max_votes)
        
        # Sort by timestamp for deterministic processing
        sampled.sort(key=lambda e: e.timestamp)
        
        return sampled
    
    def process_batch_voting(self, user_name: str, time_of_day: str, 
                            voting_entries: List[VotingEntry],
                            voting_buffer: VotingBuffer):
        """
        Process batch voting entries - execute economics for sampled votes.
        
        All votes processed in single transaction with per-user lock.
        Shame Penalty limited to max 2 per tracker.
        
        Args:
            user_name: User name
            time_of_day: 'day' or 'night' (twilight converted to 'day')
            voting_entries: Sampled voting entries to process
            voting_buffer: VotingBuffer for tracking Shame count
        """
        user_pool = self.users.get(user_name)
        if not user_pool:
            print(f"[BATCH-VOTE] WARNING: User {user_name} not found")
            return
        
        # Statistics
        anchor_wins = 0
        anchor_wins_skipped = 0
        dynamic_wins = 0
        
        # Get max Shame limit from config
        max_shame_per_tracker = self.config.get('batch_voting', {}).get('max_shame_per_tracker', 2)
        
        with user_pool.lock:
            # Process each vote
            for entry in voting_entries:
                if entry.is_anchor:
                    # Check if we can still apply Shame for this tracker
                    if voting_buffer.can_apply_shame(max_shame_per_tracker):
                        # SHAME PENALTY
                        user_pool.process_win(is_anchor=True, time_of_day=time_of_day, 
                                            winner_embedding=None)
                        voting_buffer.record_shame()
                        anchor_wins += 1
                    else:
                        # Shame limit reached - skip this Anchor win
                        anchor_wins_skipped += 1
                else:
                    # ZERO-SUM
                    user_pool.process_win(is_anchor=False, time_of_day=time_of_day,
                                        winner_embedding=entry.winner_embedding)
                    dynamic_wins += 1
            
            print(f"[BATCH-VOTE] {user_name}/{time_of_day}: {dynamic_wins} Dynamic wins, "
                  f"{anchor_wins} Shame applied, {anchor_wins_skipped} Shame skipped (limit reached)")
    
    def process_tracker_lost(self, tracker_id: int) -> int:
        """
        Process tracker lost event - batch voting + queue flush.
        
        This is the main entry point called when a tracker disappears.
        Executes complete pipeline:
        1. Sample voting entries (max 100)
        2. Process batch voting (economics)
        3. Flush queue to Dynamic Pool
        4. Cleanup voting buffer
        
        Args:
            tracker_id: Tracker ID that was lost
            
        Returns:
            Number of patterns transferred from queue to Dynamic Pool
        """
        buffer = self.voting_buffers.get(tracker_id)
        
        if not buffer:
            print(f"[TRACKER-LOST] No voting buffer for tracker {tracker_id}")
            return 0
        
        user_name = buffer.user_name
        time_of_day = buffer.time_of_day
        total_entries = buffer.size()
        duration = buffer.get_duration()
        
        print(f"[TRACKER-LOST] Tracker {tracker_id} ({user_name}/{time_of_day}): "
              f"{total_entries} entries, {duration:.1f}s duration")
        
        # STEP 1: Sample voting entries (max 100)
        votes_to_process = self.select_voting_sample(buffer.entries, self.max_votes_per_tracker)
        
        print(f"[BATCH-VOTE] Processing {len(votes_to_process)} votes "
              f"(sampled from {total_entries})")
        
        # STEP 2: Process batch voting (economics)
        # Convert twilight to day for economics
        actual_time = 'day' if time_of_day == 'twilight' else time_of_day
        self.process_batch_voting(user_name, actual_time, votes_to_process, buffer)
        
        # STEP 3: Flush queue to Dynamic Pool
        transferred = self.flush_user_queue(user_name, actual_time)
        
        print(f"[FLUSH] Completed: {transferred} patterns transferred from queue to Dynamic Pool")
        
        # STEP 4: Cleanup voting buffer
        del self.voting_buffers[tracker_id]
        
        return transferred
    
    def check_user_similarity(self, user: str, embedding: np.ndarray, 
                               time_of_day: str) -> Tuple[float, bool]:
        """
        Check similarity of embedding against user's existing patterns.
        Used to validate entries when adding to empty queue.
        
        Args:
            user: User name
            embedding: L2-normalized float32[512]
            time_of_day: 'day' or 'night'
            
        Returns:
            (best_score, has_patterns) - best similarity score and whether user has patterns
        """
        user_pool = self.users.get(user)
        if not user_pool:
            return 0.0, False
        
        best_score = 0.0
        has_patterns = False
        
        # Select pools based on time_of_day
        if time_of_day == 'day':
            dynamic = user_pool.day_dynamic
            anchors = user_pool.day_anchors
        else:
            dynamic = user_pool.night_dynamic
            anchors = user_pool.night_anchors
        
        # Check against Dynamic Pool
        for slot in dynamic.slots:
            if slot.points > 0:
                emb = slot.load_embedding()
                if emb is not None:
                    has_patterns = True
                    score = float(np.dot(embedding, emb))
                    if score > best_score:
                        best_score = score
        
        # Check against Anchors
        for anchor_slot in anchors.slots:
            emb = anchor_slot.load_embedding()
            if emb is not None:
                has_patterns = True
                score = float(np.dot(embedding, emb))
                if score > best_score:
                    best_score = score
        
        return best_score, has_patterns
    
    def add_to_queue(self, user: str, raw_crop: np.ndarray, aligned_face: np.ndarray,
                     embedding: np.ndarray, metadata: dict) -> bool:
        """
        Add calibration-quality face to user's queue.
        
        Performs two validation checks on EVERY embedding:
        1. Contamination protection: Validates that embedding matches existing patterns
           (similarity >= threshold_day/night) to prevent tracker jumping to wrong person.
           Works regardless of queue state.
        2. Redundancy protection: Rejects embeddings too similar to existing patterns
           (similarity > similarity_threshold_queue) to avoid storing duplicates.
        
        Args:
            user: User name
            raw_crop: Original face crop (RGB)
            aligned_face: Aligned 112x112 (RGB)
            embedding: L2-normalized float32[512]
            metadata: Dict with tracker_id, sharpness, pose, is_day, is_twilight, etc.
        
        Returns:
            True if added, False if queue full, twilight, contamination, or too similar
        """
        # Skip twilight - uncertain lighting, not suitable for patterns
        if metadata.get('is_twilight', False):
            return False
        
        # Get or create user pool
        user_pool = self.users.get(user)
        if not user_pool:
            # Create new user
            with self.global_lock:
                user_pool = UserPool(user, self.base_dir, self.config)
                user_pool.load_from_disk()
                self.users[user] = user_pool
                print(f"[POOL_MANAGER] Created new user: {user}")
        
        # Select queue and threshold based on time of day
        is_day = metadata.get('is_day', True)
        queue = user_pool.day_queue if is_day else user_pool.night_queue
        time_of_day = 'day' if is_day else 'night'
        
        # Get similarity threshold for validation
        if is_day:
            similarity_threshold = self.threshold_day
        else:
            similarity_threshold = self.threshold_night
        
        with user_pool.lock:
            # Check similarity against all existing patterns
            best_score, has_patterns = self.check_user_similarity(user, embedding, time_of_day)
            
            # CONTAMINATION PROTECTION: Always validate that embedding matches user's patterns
            # Prevents tracker jumping to different person
            if has_patterns and best_score < similarity_threshold:
                # Embedding doesn't match user's patterns - tracker may have jumped
                print(f"[QUEUE-REJECT] {user}/{time_of_day}: similarity {best_score:.3f} < {similarity_threshold:.2f} (tracker contamination protection)")
                return False
            
            # REDUNDANCY PROTECTION: Reject if too similar to existing patterns
            if has_patterns and best_score > self.similarity_threshold_queue:
                print(f"[QUEUE-REJECT] {user}/{time_of_day}: similarity {best_score:.3f} > {self.similarity_threshold_queue:.2f} (too similar to existing pattern)")
                return False
            
            # Log queue start if this is the first entry
            if queue.is_empty() and has_patterns:
                print(f"[QUEUE-START] {user}/{time_of_day}: new series, similarity={best_score:.3f}")
            
            # Add to queue
            success = queue.add(raw_crop, aligned_face, embedding, metadata)
            if success:
                queue.save_state()
                time_str = "Day" if is_day else "Night"
                print(f"[QUEUE] Added for {user} ({time_str}, queue size={queue.size()})")
            return success
    
    def flush_user_queue(self, user: str, time_of_day: str) -> int:
        """
        Flush user's queue to Dynamic Pool when tracker disappears.
        
        Called by pipeline when tracker is lost. Transfers as many
        entries as possible to Dynamic Pool, then clears queue.
        
        Args:
            user: User name
            time_of_day: 'day' or 'night'
            
        Returns:
            Number of entries transferred
        """
        user_pool = self.users.get(user)
        if not user_pool:
            print(f"[FLUSH] WARNING: User {user} not found")
            return 0
        
        with user_pool.lock:
            transferred = user_pool.flush_queue(time_of_day)
        
        return transferred
    
    def get_stats(self) -> dict:
        """Get global statistics."""
        stats = {
            'total_users': len(self.users),
            'total_matches': self.total_matches,
            'total_comparisons': self.total_comparisons,
            'users': {}
        }
        
        for user_name, user_pool in self.users.items():
            stats['users'][user_name] = {
                'day_dynamic_points': user_pool.day_dynamic.get_total_points(),
                'night_dynamic_points': user_pool.night_dynamic.get_total_points(),
                'day_anchors': len(user_pool.day_anchors.slots),
                'night_anchors': len(user_pool.night_anchors.slots),
                'day_queue': user_pool.day_queue.size(),
                'night_queue': user_pool.night_queue.size(),
            }
        
        return stats
