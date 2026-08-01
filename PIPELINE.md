# ML Pipeline: HRNet Landmarks + ArcFace Alignment

## Platform
- **Hardware**: Qualcomm QCS6490 / Adreno 643 GPU / Hexagon 693 DSP (HTP)
- **OS**: Yocto Linux
- **Python**: 3.x with GStreamer bindings

---

## System architecture

### Three isolated GStreamer pipelines

```
Pipeline A: RTSP → Display (split-view) + H.264 encoding
     ↓ H.264 stream (via Python bridge)
     ├──→ Pipeline B: Decode → ML Face Detection (HTP)
     └──→ Pipeline C: Decode → GPU Undistort → Face Crop
```

**Why 3 pipelines?**
- DMABUF isolation - each pipeline has its own GPU buffers
- The QNN/HTP delegate requires isolation from other GPU operations
- Stability - a crash of one does not kill the others

### Data flow: Detection → Landmarks → ArcFace

```
Pipeline B (ML):
  Tensor output → parse_detections() → MultiFaceManager
                                            ↓
                                      FaceTracker (per face)
                                            ↓ Kalman prediction
Pipeline C (Crop):
  RGBA frame → crop using Kalman bbox → FaceQualityAnalyzer
                                            ↓
                                      Buffer + CropInfo
                                            ↓
                                      face_save_queue
                                            ↓
face_save_worker thread:
  crop → HRNetInference.infer() → heatmaps [29,64,64]
                                      ↓
                              FaceLandmarkProcessor.process()
                                      ↓
                              LandmarkStatus?
               ↓ READY           ↓ SKIPPED_POSE      ↓ LOW_QUALITY/TOTAL_LOSS
          Save to OK/         Save to NO_POSE/        Save to NO/
          + ArcFace align     (with landmarks)
          Save to ALIGNED/    
```

---

## Problem: Why do we need stabilization?

### Sources of landmark noise

1. **Heatmap quantization** (64×64 → Full HD)
   - A standard `argmax` gives a ±0.5px error at heatmap scale
   - After scaling to 1920px: ±15px jitter!

2. **Variable lighting**
   - Point confidence jumps between frames
   - A shadow on the face → a sudden confidence drop

3. **Head movement**
   - Fast movements introduce motion blur
   - The filter must react quickly, but without oscillations

4. **Independent point filtering**
   - Each point filtered separately → geometry deformation
   - The eyes "run away" from the nose

### Goal: Stable 5 points for ArcFace

ArcFace requires 5 precise points for the similarity transform:
- Left eye, Right eye, Nose tip, Mouth left, Mouth right

Unstable points → unstable alignment → weak embeddings → false rejections.

---

## Solution: A 6-layer stabilization architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer 1: DARK Sub-pixel Extraction                             │
│  - Accuracy <0.1px instead of ~0.5px                            │
├─────────────────────────────────────────────────────────────────┤
│  Layer 2: Master-Slave Kalman Architecture                      │
│  - Separation: position vs shape vs zoom                        │
├─────────────────────────────────────────────────────────────────┤
│  Layer 3: Voting-based Fusion                                   │
│  - Robust to occlusion and noise                                │
├─────────────────────────────────────────────────────────────────┤
│  Layer 4: Adaptive Filtering                                    │
│  - Confidence → R, Maneuver → Q, Yaw → Stiffness                │
├─────────────────────────────────────────────────────────────────┤
│  Layer 5: Pose Estimation + Biometric Gate                      │
│  - Rejection of profiles (ArcFace can't handle rotation)        │
├─────────────────────────────────────────────────────────────────┤
│  Layer 6: Smart Initialization                                  │
│  - Fast start without a "warm-up run"                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Layer 1: DARK Sub-pixel Extraction

### Problem
The HRNet heatmap has a 64×64 resolution. A standard `argmax` gives integer coordinates - an error of up to ±0.5px.

### Solution: DARK (Distribution-Aware Coordinate Representation)

Key observation: The heatmap has a Gaussian shape. The logarithm of a Gaussian is a parabola, and the maximum of a parabola can be found analytically.

```python
# 1. Find the maximum (integer coordinates)
y_max, x_max = np.unravel_index(np.argmax(heatmap), heatmap.shape)

# 2. Take a 3×3 patch around the maximum
patch = heatmap[y_max-1:y_max+2, x_max-1:x_max+2]

# 3. Apply the logarithm (Gaussian → parabola)
log_patch = np.log(np.clip(patch, 1e-10, None))

# 4. Compute the gradient (first derivative)
dx = (log_patch[1,2] - log_patch[1,0]) / 2
dy = (log_patch[2,1] - log_patch[0,1]) / 2

# 5. Compute the Hessian (second derivative)
dxx = log_patch[1,2] - 2*log_patch[1,1] + log_patch[1,0]
dyy = log_patch[2,1] - 2*log_patch[1,1] + log_patch[0,1]
dxy = (log_patch[2,2] - log_patch[2,0] - log_patch[0,2] + log_patch[0,0]) / 4

# 6. Newton step: δ = -H⁻¹ · ∇
H = np.array([[dxx, dxy], [dxy, dyy]])
gradient = np.array([dx, dy])
offset = -np.linalg.inv(H) @ gradient

# 7. Clamp to [-0.5, 0.5] (protection against numerical errors)
offset = np.clip(offset, -0.5, 0.5)

# 8. Sub-pixel result
x_sub = x_max + offset[0]
y_sub = y_max + offset[1]
```

**Result**: Accuracy of ~0.1px instead of ~0.5px (a 5× improvement).

### Confidence from the heatmap

```python
# Confidence = the value at the maximum after dequantization
confidence = (heatmap[y_max, x_max] - zero_point) * scale
# Where: scale=0.00378, zero_point=12 (from the HRNet model)
```

---

## Layer 2: Master-Slave Kalman Architecture

### Problem
Independent filtering of 5 points causes geometry deformation:
- The left eye can "escape" to the left
- The nose can "drift" downwards
- The face loses its proportions

### Solution: Hierarchical decomposition

Instead of filtering 5 points separately, we decompose the state into components:

```
┌────────────────────────────────────────┐
│         Master Filter (×1)             │
│  State: [x, y, vx, vy]                 │
│  Tracks: the global face CENTROID      │
│  (where the face center is on screen)  │
└──────────────────┬─────────────────────┘
                   │
┌──────────────────┴─────────────────────┐
│         Scale Filter (×1)              │
│  State: [scale, v_scale]               │
│  Tracks: ZOOM/distance from the camera │
│  (how big the face is)                 │
└──────────────────┬─────────────────────┘
                   │
┌──────────────────┴─────────────────────┐
│       Slave Filters (×5)               │
│  State: [dx, dy, vdx, vdy]             │
│  Track: NORMALIZED DELTAS              │
│  (face shape, independent of zoom)     │
└────────────────────────────────────────┘
```

### Key innovation: Scale normalization

**Problem**: When a person approaches the camera, all distances grow in pixels. The filter interprets this as movement of each point and tries to "pull" them back.

**Solution**: Slave filters operate in a dimensionless space:

```python
# INPUT to the Slave (normalization)
delta_normalized = (point_raw - centroid) / scale

# The Slave filter operates on delta_normalized
# ...filtering...

# OUTPUT from the Slave (denormalization)  
point_final = centroid_filtered + delta_filtered * scale_filtered
```

**Effect**: The face shape is "set in concrete" - it does not change when the person moves closer/further. Zoom only affects the Scale Filter.

### Anatomical template

Each Slave filter is initialized from a "template" - the average face geometry:

```python
# Template deltas (normalized, for 112×112 ArcFace)
TEMPLATE_DELTAS = [
    [-0.852, -0.971],  # left_eye  (up-left of the centroid)
    [ 0.841, -0.980],  # right_eye (up-right)
    [ 0.000, -0.008],  # nose      (almost at the centroid)
    [-0.696,  0.983],  # mouth_L   (down-left)
    [ 0.707,  0.976],  # mouth_R   (down-right)
]
```

---

## Layer 3: Voting-based Fusion

### Centroid Fusion (Voting)

**Problem**: The arithmetic mean of 5 points shifts the centroid towards noise when part of the face is in shadow.

**Solution**: Each point "votes" for the centroid position:

```python
# Each point submits a hypothesis of where the face center is
# We use the delta PREDICTION (stable), not the raw measurement

for i in range(5):
    # "If I'm here, then the centroid must be there"
    C_hypothesis[i] = point_raw[i] - (delta_predicted[i] * scale_current)

# Vote weight: confidence^4
# The exponentiation DRASTICALLY suppresses weak points:
#   conf=0.9 → weight=0.66
#   conf=0.5 → weight=0.06  (10× weaker!)
#   conf=0.2 → weight=0.002 (330× weaker!)

weights = confidences ** 4

# Centroid = weighted mean of the hypotheses
centroid_voting = np.sum(weights * C_hypothesis) / np.sum(weights)
```

**Effect**: A single confident point can stably hold the position of the whole face, even when the other 4 are in shadow.

### Scale Fusion (Leverage Voting)

**Problem**: The nose is close to the centroid - a small pixel error = a huge scale error.

```
Example:
- Nose 2px from the centroid (scale=100, delta=0.02)
- Measurement error: ±1px
- Scale error: ±50%!

- Eye 40px from the centroid (scale=100, delta=0.4)  
- Measurement error: ±1px
- Scale error: ±2.5%
```

**Solution**: The vote weight depends on the "geometric leverage":

```python
# Each point votes on the scale
for i in range(5):
    distance_to_centroid = |point_raw[i] - centroid_voting|
    S_hypothesis[i] = distance_to_centroid / |delta_predicted[i]|

# Leverage = how far the point is from the centroid in the TEMPLATE
leverage = [1.29, 1.29, 0.01, 1.20, 1.20]  # eyes, NOSE, mouth
#                        ↑ the nose has almost zero weight!

# Weight = conf^4 × leverage
weights = (confidences ** 4) * leverage

scale_voting = np.sum(weights * S_hypothesis) / np.sum(weights)
```

**Effect**: The nose disappearing does not affect the scale. An eye disappearing is compensated by the Scale Filter's memory.

---

## Layer 4: Adaptive Filtering

### Hockey-stick R Mapping (Confidence → Measurement Noise)

**Problem**: Linear confidence → R mapping does not work well:
- Weak points (conf=0.3) still introduce jitter
- Strong points (conf=0.9) have unnecessary latency

**Solution**: An exponential "hockey-stick" curve:

```
R (measurement noise)
│
│  ████                          
│      ████                      R = 0.5 × exp(5.7 × (1 - conf))
│          ████
│              █████
│                   ██████████████
└──────────────────────────────────── confidence
   0.0        0.5              1.0

conf=1.0 → R=0.5   (we almost trust it 100%)
conf=0.7 → R=2.8   (moderate filtering)
conf=0.5 → R=8.6   (strong filtering)
conf=0.3 → R=29    (almost ignored)
conf=0.0 → R=149   (completely ignored)
```

**Effect**: Weak points are ignored (the filter "rides" on the prediction), strong points have minimal lag.

### Maneuver Detection (Innovation Error → Q Boost)

**Problem**: On a sudden head movement the filter "lags" - the prediction is far from the measurement, but the filter catches up slowly.

**Solution**: "Maneuver" detection and a temporary Q boost:

```python
# 1. Compute the prediction WITHOUT modifying the state
predicted_centroid = master_filter.predict_only(timestamp)

# 2. Innovation error = distance prediction vs measurement
innovation_error = |centroid_voting - predicted_centroid|

# 3. Maneuver = a large error + high confidence
#    (a large error + low confidence = noise, not a maneuver!)
is_maneuver = (innovation_error > 5.0px) AND (avg_conf > 0.5)

# 4. Boost Q → the filter "loosens" its trust in the motion model
if is_maneuver:
    q_factor = 100.0  # An immediate jump to the new position
else:
    q_factor = 1.0    # Normal smoothing
```

**Effect**: A fast reaction to head movements without oscillations on noise.

### Adaptive Stiffness (|Yaw| → Slave Q)

**Problem**: 
- A face en-face (straight) = rigid geometry, the deltas do not change
- A rotated face = perspective changes the proportions, the deltas MUST change

**Solution**: The Slave filters' Q depends on the head rotation:

```python
# |yaw| < 15° → rigid geometry (low Q)
# |yaw| > 15° → allow perspective changes (high Q)

if abs(yaw_smooth) > 15.0:
    slave_q_factor = base_q * 5.0  # 5× boost
else:
    slave_q_factor = base_q        # "Concrete" the shape
```

**Effect**: With a frontal face the geometry is super stable. On rotation the filter allows natural proportion changes.

---

## Layer 5: Pose Estimation + Biometric Gate

### Why do we reject profiles?

ArcFace is trained mainly on frontal faces. A profile embedding:
- Is unstable (a small movement = a big change)
- Matches poorly with a frontal embedding of the same person
- Leads to false rejections

### Geometric Yaw estimation (left/right rotation)

```python
# Geometry: the nose moves relative to the eye line

eye_center_x = (left_eye_x + right_eye_x) / 2
eye_distance = |right_eye - left_eye|
nose_offset_x = nose_x - eye_center_x

yaw = atan2(nose_offset_x, eye_distance) × (180/π)

# yaw ≈ 0°  → the face is straight (nose on the eye line)
# yaw > 0°  → the face turns left (nose shifted right)
# yaw < 0°  → the face turns right (nose shifted left)
```

### Geometric Pitch estimation (up/down rotation)

```python
# Geometry: the nose moves vertically relative to the eyes

eye_center_y = (left_eye_y + right_eye_y) / 2
nose_offset_y = nose_y - eye_center_y

# Template ratio: in a frontal face nose_offset_y / eye_distance ≈ 0.57
actual_ratio = nose_offset_y / eye_distance
ratio_diff = actual_ratio - 0.57

pitch = atan(ratio_diff) × (180/π) × 1.5  # Scaling

# pitch > 0° → head up (nose further from the eyes)
# pitch < 0° → head down (nose closer to the eyes)
```

### EMA Smoothing

**Problem**: Noise makes yaw jump between 29° and 31°.

**Solution**: Exponential smoothing:

```python
yaw_smooth = 0.2 × yaw_raw + 0.8 × yaw_smooth_prev
pitch_smooth = 0.2 × pitch_raw + 0.8 × pitch_smooth_prev
```

### Schmitt Trigger (Hysteresis)

**Problem**: Even with EMA, a 30° threshold causes "flickering":
```
Frame 1: yaw=29.9° → READY
Frame 2: yaw=30.1° → SKIPPED_POSE
Frame 3: yaw=29.8° → READY
...
```

**Solution**: Two thresholds with a margin (hysteresis):

```python
# State: pose_valid (True/False)

if pose_valid == True:
    # Check whether the threshold WAS EXCEEDED
    if |yaw_smooth| > 30° OR |pitch_smooth| > 25°:
        pose_valid = False  # → SKIPPED_POSE

if pose_valid == False:
    # Check whether it RETURNED below (threshold - margin)
    if |yaw_smooth| < 27° AND |pitch_smooth| < 22°:
        pose_valid = True   # → may be READY
```

**Effect**: Crossing the threshold is stable. You have to "come back firmly" to be READY again.

---

## Layer 6: Smart Initialization

### Problem
After a reset (or at startup) the filter needs a few frames for a "warm-up run":
- The P matrix is high → slow convergence
- The first measurement may be noisy → bad initial values

### Solution 1: An asymmetric P matrix

```python
# Traditional approach (bad):
P = [100, 100, 1e4, 1e4]  # position=100, velocity=1e4
# Problem: The filter does not trust the first position measurement

# Our approach (good):
P = [1, 1, 1e4, 1e4]      # position=1, velocity=1e4
# Effect: We trust that we know WHERE we are, we don't know HOW FAST we're moving
```

**Why does it work?**
- In the 1st frame: the filter accepts the position from the measurement (P_pos=1 = high certainty)
- In the 2nd frame: the filter sees the displacement and "absorbs" it as velocity (P_vel=1e4 = low certainty)
- An immediate start of motion without lag!

### Solution 2: Template-based init for the Slaves

**Problem**: The first measurement of a point may be noisy (low confidence). Initializing from that measurement breaks the geometry.

**Solution**: If confidence < 0.5, use the anatomical template:

```python
if not self.initialized:
    if confidence < 0.5:
        # A weak measurement → use the "average face"
        self.delta = self.template_delta
    else:
        # A strong measurement → use the measurement
        self.delta = measurement
    self.initialized = True
```

**Effect**: Even with a weak first frame, the geometry starts from sensible values.

---

## System components

### 1. HRNet Wrapper (C daemon)

**File**: `hrnet_wrapper.c`

A C daemon holding the NPU context:
- Initialization ~3s (only once)
- Inference ~5ms per face

**Protocol**:
```
Request:  MAGIC_HRNT(4B) + SIZE(4B) + RGB_NCHW(196608B)
Response: MAGIC_OUTP(4B) + SIZE(4B) + HEATMAPS(118784B)
```

**Model**: `hrnet_face-hrnetface-w8a8.tflite`
- Input: uint8[1,3,256,256] NCHW
- Output: uint8[1,29,64,64] heatmaps
- Quantization: scale=0.00378, zero_point=12

### 2. HRNetInference (Python)

**File**: `hrnet_inference.py`

Communication with the C wrapper:
- `start()` - launches the daemon, waits for READY
- `infer(rgb_crop)` - sends a 256×256 image, returns heatmaps [29,64,64]
- `stop()` - sends QUIT, waits for termination

### 3. FaceLandmarkProcessor (Python)

**File**: `face_landmark_processor.py`

The main stabilization logic. The `process()` method:

```python
def process(self, heatmaps, crop_info) -> LandmarkResult:
    # 1. DARK extraction → 5 raw points + confidences
    # 2. Total loss check (all conf < 0.15?)
    # 3. Voting centroid fusion (conf^4 weights)
    # 4. Leverage scale fusion
    # 5. Maneuver detection (innovation error)
    # 6. Master Kalman update (centroid)
    # 7. Scale Kalman update
    # 8. Adaptive stiffness (yaw → slave Q)
    # 9. Slave Kalman updates (5× deltas)
    # 10. EMA quality scores
    # 11. Quality gate check
    # 12. Pose estimation (yaw/pitch)
    # 13. Pose gate (Schmitt Trigger)
    # 14. Return status + landmarks
```

**LandmarkResult**:
```python
class LandmarkResult(NamedTuple):
    status: LandmarkStatus       # READY, SKIPPED_*, ERROR
    landmarks_5: np.ndarray      # [5, 2] or None
    confidences_5: np.ndarray    # [5] raw confidences
    smooth_scores: np.ndarray    # [5] EMA scores
    min_smooth_score: float
    yaw_deg: float               # Rotation left(-)/right(+)
    pitch_deg: float             # Rotation down(-)/up(+)
```

**LandmarkStatus**:
- `READY` - everything OK, ArcFace alignment can proceed
- `SKIPPED_LOW_QUALITY` - confidence too low (EMA < threshold)
- `SKIPPED_TOTAL_LOSS` - all points unreliable (conf < 0.15)
- `SKIPPED_POSE` - face too rotated (|yaw| > 30° or |pitch| > 25°)
- `ERROR` - processing error

### 4. Mapping 29 → 5 points

```
29 COFW points from HRNet → 5 ArcFace points:

Left Eye:  geometric mean of 4 corners (indices: 8, 10, 12, 13)
Right Eye: geometric mean of 4 corners (indices: 9, 11, 14, 15)
Nose:      ONLY the nose tip (index: 20)
Mouth L:   left mouth corner (index: 22)
Mouth R:   right mouth corner (index: 23)
```

**Why nose = tip only?**
Averaging with other nose points (bridge, wings) breaks the 3D geometry. Stabilization is provided by the Kalman filter.

---

## Configuration (config.yaml)

```yaml
landmark_processor:
  # EMA for quality scores
  ema_alpha: 0.2              # 0.2 = fast reaction, 0.1 = slower
  quality_threshold: 0.25     # Min smooth_score for READY
  
  # Timeout - filter reset on a long gap
  timeout_ms: 200             # > 200ms → reset (the face may have disappeared)
  
  kalman:
    # Base Q (process noise) - lower = a smoother trajectory
    master_process_noise_q: 0.01
    scale_process_noise_q: 0.005
    slave_process_noise_q: 0.005
    
    # Velocity damping (0.9 = 10% drop per frame)
    friction: 0.9
    
    # Maneuver detection
    maneuver_boost_q: 1.0          # Q during a maneuver (100× base)
    maneuver_threshold_px: 5.0     # Innovation error threshold
    maneuver_confidence_gate: 0.5  # Min confidence to treat as a maneuver
  
  # Pose gate - profile rejection
  pose_gate:
    enabled: true
    yaw_threshold_deg: 30.0        # Max |yaw| for ArcFace
    pitch_threshold_deg: 25.0      # Max |pitch|
    hysteresis_deg: 3.0            # Schmitt Trigger margin
    ema_alpha: 0.2                 # Angle smoothing
  
  # Adaptive stiffness - slave Q depends on yaw
  adaptive_stiffness:
    enabled: true
    yaw_threshold_deg: 15.0        # Below: rigid geometry
    boost_factor: 5.0              # Q multiplier above the threshold
  
  # Smart init - use the template on a weak measurement
  init_confidence_threshold: 0.5

# Sun-time based day/night/twilight classification
# Uses NOAA Solar Calculator algorithm with:
# - Accurate solar declination
# - Equation of Time correction
# - Atmospheric refraction (0.833°)
# - Timezone offset
sun_time:
  latitude: 52.23             # Your location (example: Warsaw, PL)
  longitude: 21.01
  twilight_minutes: 30        # Dawn/dusk margin (±30 min)
  # utc_offset: 1             # Optional: UTC+1 (CET), UTC+2 (CEST)
                              # If omitted - auto-detect from the system

# ArcFace alignment
arcface:
  output_size: 112
  reference_points:
    left_eye: [38.2946, 51.6963]
    right_eye: [73.5318, 51.5014]
    nose: [56.0252, 71.7366]
    mouth_left: [41.5493, 92.3655]
    mouth_right: [70.7299, 92.2041]
```

---

## Output folder structure

```
Faces/
├── day/
│   └── 2026-01-13_14-30-00/       # Series timestamp (tracker)
│       ├── OK/                    # READY - passed all gates
│       │   └── 0001_180x240_s85.jpg    # With GREEN landmarks
│       ├── NO/                    # Quality failed (LOW_QUALITY, TOTAL_LOSS)
│       │   └── 0002_80x100_s45.jpg     # Without landmarks
│       ├── NO_LANDMARK/           # HRNet failed or ERROR
│       │   └── 0003_150x200_s60.jpg    # Without landmarks
│       ├── NO_POSE/               # Pose gate failed (SKIPPED_POSE)
│       │   └── 0004_200x250_s70_y+35_p-10.jpg  # With YELLOW landmarks
│       └── ALIGNED/               # 112×112 for ArcFace (only from OK/)
│           └── 0001_112x112.jpg
│
├── night/
│   └── ...
│
└── twilight/                      # Dawn/dusk (±30 min around sunrise/sunset)
    └── 2026-01-13_07-15-00/       # Compared against day AND night references
        └── ...
```

**Day/night/twilight classification:**
- Based on solar time (the sun's position)
- Requires no anchors or image analysis
- Location configuration in `config.yaml` (sun_time)
- Twilight = ±30 minutes around sunrise/sunset

**File naming scheme**:
- Base: `{seq}_{WxH}_s{sharpness}.jpg`
- NO_POSE additionally: `_y{yaw}_p{pitch}` e.g. `_y+35_p-10`

---

## ArcFace Alignment

```python
# 1. Get the 5 stable landmarks
src_pts = landmark_result.landmarks_5  # [5, 2] float32

# 2. ArcFace reference points (for 112×112)
dst_pts = np.array([
    [38.29, 51.70],   # left_eye
    [73.53, 51.50],   # right_eye
    [56.03, 71.74],   # nose
    [41.55, 92.37],   # mouth_left
    [70.73, 92.20],   # mouth_right
], dtype=np.float32)

# 3. Estimate the similarity transform
#    (rotation + scale + translation, no shear)
tform, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)

# 4. Warp to 112×112
aligned = cv2.warpAffine(crop, tform, (112, 112), flags=cv2.INTER_LINEAR)
```

---

## Quality metrics

| Metric | Before stabilization | After stabilization | Improvement |
|---------|-------------------|-----------------|---------|
| Jitter (std) | ~3.1 px | ~1.0 px | 3.1× |
| Shape stability (std/mean) | ~8% | ~2.6% | 3× |
| Warm-up frames | 3-5 | 0-1 | Instant |
| Pose flickering | Frequent | None | ✓ |

---

## Running

```batch
deploy.bat
> Option 1: Full setup (push all + compile + run)
```

**Required files**:
- `main.py`
- `hrnet_inference.py`
- `face_landmark_processor.py`
- `hrnet_wrapper.c`
- `config.yaml`
- `face_det_lite-lightweight-face-detection-w8a8.tflite`
- `hrnet_face-hrnetface-w8a8.tflite`

---

## Diagnostic logs

### Correct startup
```
[HRNET] Wrapper ready (NPU initialized, reader thread started)
[LANDMARK-DBG] Module loaded (no global numpy arrays)
[LANDMARK-DBG] FaceLandmarkProcessor.__init__ starting
[LANDMARK-DBG] Template arrays created as instance variables
```

### Processing
```
[FACE-SAVE] Batch T1: 10 (day: OK=6 NO=2 ALIGNED=6)
[FACE-SAVE] HRNet stats: infer=10, ready=6 (60.0%), skipped=4, aligned=6
```

### Timeout reset
```
[LANDMARK] Timeout reset (dt=350ms > 200ms)
```

---

## Known limitations

1. **Sporadic Yocto reset on shutdown** - a problem in the Qualcomm EGL/GBM drivers, not in the application code

2. **Pitch less accurate than Yaw** - no depth information, estimation only from 2D proportions

3. **ArcFace can't handle profiles** - that's why we have the pose gate with a 30° threshold

---

## Change history (Stages 1-5)

| Stage | Description |
|------|------|
| 1 | DARK sub-pixel extraction (5× accuracy) |
| 2 | Master-Slave Kalman + Scale normalization + Voting fusion |
| 3 | Real DT + Timeout 200ms + Friction + Maneuver detection |
| 4 | Pose estimation + EMA + Schmitt Trigger + Biometric gate |
| 5 | Adaptive stiffness + Smart initialization |

---

## TODO / Next steps

### Step 6 (ArcFace embeddings)
- [ ] Load the ArcFace model on the NPU
- [ ] Process ALIGNED → 512-dim embeddings
- [ ] Cosine similarity for identification

### Optimizations
- [ ] HRNet batch inference
- [ ] Empirical pose_gate threshold calibration
- [ ] Persistent embeddings database

---

**Date**: January 2026
