# Biometric Door Access System on Qualcomm QCS6490 (Quectel Pi H1)

An edge-AI face recognition system that controls physical door access. It runs fully on-device on a Quectel Pi H1 (Qualcomm QCS6490: Adreno 643L GPU + Hexagon v68 NPU) under Yocto Linux, processing an RTSP camera stream in real time and driving two actuators: a Hikvision video intercom (door release + button backlight) and a SwitchBot Lock Ultra smart lock over BLE (protocol reverse-engineered, AES-128-CTR).

## Highlights

- Full on-device ML pipeline: face detection, landmark estimation and face recognition run on the Hexagon NPU (QNN TFLite Delegate); no cloud, no external server.
- Three isolated GStreamer pipelines (display/H.264 distribution, ML inference, GPU crop/undistort) for DMABUF isolation and crash containment.
- 6-layer landmark stabilization: DARK sub-pixel extraction, Master-Slave Kalman architecture with scale normalization, voting-based fusion, adaptive filtering, pose gating with a Schmitt trigger, smart initialization. Details in README_step5.md.
- Adaptive biometric pattern economy: a self-maintaining pool of face templates with a zero-sum point economy, batch voting and multi-layer contamination protection. Details in BIOMETRIC_POOL_SYSTEM.md.
- Crash-safe data layer: SHA-256 checksums, dual atomic .tar backups and a three-level boot recovery cascade. Details in BIOMETRIC_POOL_Integrity.md.
- SwitchBot Lock Ultra BLE protocol reverse engineering (Wireshark + pySwitchbot cross-checks), documented in switchbot_lock/PROTOCOL_INFO.md.
- Autonomous operation as a systemd service with NPU environment bootstrapping, hardware group setup, watchdog restarts and log rotation. Details in service/SERVICE_DOCUMENTATION.md.

## Architecture

```
RTSP camera (fisheye)
   │
   ▼
Pipeline A: RTSP → display (split-view) + H.264 distribution
   ├──→ Pipeline B: decode → face detection (NPU, face_det_lite)
   └──→ Pipeline C: decode → GPU undistort → face crop
                                   │
                                   ▼
              HRNet landmarks (NPU, C daemon) → 6-layer stabilization
                                   │
                                   ▼
              ArcFace alignment → ArcFace embedding (NPU, C daemon)
                                   │
                                   ▼
              Biometric pool matching + batch voting economy
                                   │
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
        Hikvision intercom (HTTP ISAPI)   SwitchBot Lock Ultra (BLE)
        door release + backlight          4-daemon orchestrator
```

Main components:

| File | Role |
|------|------|
| `step5.py` | Orchestrator: GStreamer pipelines, trackers, workers, integrations |
| `hrnet_wrapper.c` / `hrnet_inference.py` | NPU daemon + Python client for HRNet landmarks |
| `arcface_wrapper.c` / `arcface_inference.py` | NPU daemon + Python client for ArcFace embeddings |
| `face_landmark_processor.py` | 6-layer landmark stabilization (Kalman, voting, pose gate) |
| `biometric_pool_manager.py` | Biometric template pool with adaptive point economy |
| `pool_integrity.py` | Checksums, backups, boot recovery, background worker |
| `door_access_controller.py` | Hikvision intercom control (backlight + door open) |
| `switchbot_lock/` | SwitchBot Lock Ultra: BLE, crypto, daemons, orchestrator |
| `service/` | systemd unit, env file, runtime wrapper, docs |
| `step5.bat` | Windows deployment/management tool (ADB push, compile, service) |
| `config.yaml` | All runtime parameters (camera, models, thresholds, integrations) |

## Hardware / platform

- Quectel Pi H1 (Qualcomm QCS6490), stock Quectel Yocto Linux image (v3) — no custom OS build required
- RTSP camera with fisheye lens (Kannala-Brandt undistortion on GPU)
- Hikvision video intercom (ISAPI over HTTP/HTTPS)
- SwitchBot Lock Ultra (BLE)

## Models (not included in this repository)

The `.tflite` models are NOT part of this repo and must be obtained separately:

1. **Face detection** — `face_det_lite` (Lightweight-Face-Detection): download the w8a8 variant from [Qualcomm AI Hub](https://aihub.qualcomm.com/models/face_det_lite).
2. **Facial landmarks** — `hrnet_face` (Facial-Landmark-Detection): download the w8a8 variant from [Qualcomm AI Hub](https://aihub.qualcomm.com/models).
3. **Face recognition** — ArcFace: obtain the model and quantize it to full INT8 yourself for your target device and camera. Quantization calibration should use images from *your* camera for best accuracy.

Expected filenames (see `config.yaml` and `step5.bat`):

```
face_det_lite-lightweight-face-detection-w8a8.tflite
hrnet_face-hrnetface-w8a8.tflite
arcface_full_int8.tflite
```

Always download the latest ready-made models from Qualcomm AI Hub and check their licenses before use. Re-quantize / re-calibrate for your own camera rather than reusing someone else's artifacts.

## Getting started

1. Flash the Quectel-provided Yocto image on the Pi H1 and connect it via ADB.
2. Copy `config.yaml` and fill in your values (RTSP URL, camera credentials, location, thresholds). Fill in `switchbot_lock/config_switchbot.yaml` with your lock's MAC address and encryption key (obtained from the SwitchBot API — see `switchbot_lock/PROTOCOL_INFO.md`).
3. Place the three `.tflite` models (see above) in the project root.
4. Run `step5.bat` on Windows and use option 1 (full setup: push, compile C wrappers on-device, run) or option 10 (install as an autonomous systemd service).

Python dependencies on the device (present in the Quectel Yocto image or installable via pip): `numpy`, `opencv-python`, `pyyaml`, `requests`, `cryptography`, `dbus-python`, `PyGObject` (GStreamer bindings).

## Security notes

- All credentials (camera password, RTSP URL, lock encryption key, MAC) live in `config.yaml` / `config_switchbot.yaml`. The committed files contain placeholders only — never commit your filled-in configs.
- `BiometricData/` contains only the empty directory structure; biometric templates are generated at runtime and stay on the device.
- This is a hobby/portfolio project. If you adapt it to a real door, treat it as a convenience layer, not as a primary security system.

## Documentation

- [README_step5.md](README_step5.md) — ML pipeline and landmark stabilization deep dive
- [BIOMETRIC_POOL_SYSTEM.md](BIOMETRIC_POOL_SYSTEM.md) — biometric template pool and point economy
- [BIOMETRIC_POOL_Integrity.md](BIOMETRIC_POOL_Integrity.md) — data integrity, backups, recovery
- [service/SERVICE_DOCUMENTATION.md](service/SERVICE_DOCUMENTATION.md) — systemd service, NPU environment, debugging history
- [switchbot_lock/PROTOCOL_INFO.md](switchbot_lock/PROTOCOL_INFO.md) — SwitchBot Lock Ultra BLE protocol (reverse engineering)

## Development notes

The project was developed in an AI-assisted workflow: code written with Claude (Anthropic), with design review and idea supervision via Gemini (Google). Architecture, hardware integration, debugging and validation on the physical device by the author.

## License

MIT — see [LICENSE](LICENSE).
