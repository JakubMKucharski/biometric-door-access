# Contributing

Thanks for your interest in this project! It started as a personal/portfolio build and is growing into a community project, so contributions are welcome — from typo fixes to new hardware integrations.

## What contributions are most welcome

- **Liveness / anti-spoofing detection** — the single biggest missing feature (see Roadmap in README.md)
- **Support for other cameras** — the RTSP input is generic, but undistortion assumes a fisheye lens; contributions making the lens model configurable are welcome
- **Support for other smart locks** — the SwitchBot integration is modular (`switchbot_lock/`); a similar module for another lock brand would fit right in
- **Support for other Qualcomm boards** — the pipeline targets QCS6490/Hexagon v68; ports to other QNN-capable SoCs (e.g. QCS8550, Hexagon v73) are interesting
- **ArcFace quantization tooling** — scripts that automate INT8 quantization + calibration from a user's own camera footage
- **Documentation improvements** — clarifications, corrections, translations

## Before you start

- For anything non-trivial, **open an issue first** to discuss the approach. This avoids wasted work on changes that may not fit the architecture.
- Hardware-dependent changes (NPU, GStreamer, BLE) should state on which hardware they were tested. Not everyone has a Quectel Pi H1 — that's fine, just be explicit about what you could and could not verify.

## Development guidelines

- **Configuration over hardcoding** — all tunable values, credentials, paths and thresholds go through `config.yaml` (or `config_switchbot.yaml`). Never hardcode secrets, IPs or MACs, including in test blocks and docstrings.
- **Don't break the real-time path** — the inference loop must stay free of disk I/O and locks. Heavy work belongs in worker threads (see BIOMETRIC_POOL_Integrity.md for the pattern).
- **Keep legacy code paths** — some code marked as legacy is still referenced by other modules. Do not remove it without tracing all call sites.
- **Match the existing style** — Python with type hints where practical, descriptive log prefixes (`[MODULE] message`), English comments and docstrings.
- **One logical change per PR** — small, reviewable pull requests merge faster.

## Testing

There is no CI with device hardware, so:

- Run `python3 -m py_compile` on every Python file you touch.
- Modules with `__main__` test blocks (e.g. `switchbot_lock/lock_crypto.py`) must still pass: `python3 switchbot_lock/lock_crypto.py`.
- For pipeline changes, describe your manual test procedure in the PR (hardware, camera, observed FPS/latency).

## Pull request process

1. Fork the repo and create a branch from `main`.
2. Make your changes following the guidelines above.
3. Make sure no secrets, personal data or filled-in configs are included.
4. Open a PR using the template; link the related issue.
5. Be responsive to review feedback — the maintainer reviews in their spare time, so patience is appreciated.

## Reporting security issues

Please do **not** open public issues for security vulnerabilities — see [SECURITY.md](SECURITY.md).

## Code of Conduct

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
