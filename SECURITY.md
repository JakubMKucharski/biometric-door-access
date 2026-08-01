# Security Policy

This project controls physical door access, so security reports are taken seriously.

## Reporting a vulnerability

Please **do not open a public issue** for security vulnerabilities.

Instead, report privately via **GitHub private vulnerability reporting**: go to the repository's **Security** tab → **"Report a vulnerability"**. If that option is not visible, open a regular issue containing only the words "security issue — requesting private contact" (no details) and the maintainer will follow up through a private channel.

Include in the report: affected component/file, reproduction steps or proof of concept, and impact assessment. You can expect an acknowledgement within 7 days. This is a spare-time project, so fixes may take longer — critical issues affecting door unlocking get priority.

## Scope

In scope:

- Anything that can cause an **unauthorized unlock** (recognition bypass, BLE protocol abuse, intercom API abuse)
- Leakage of biometric data or credentials from the device
- Vulnerabilities in the daemon/orchestrator logic (e.g. race conditions leading to unsafe lock states)

Out of scope:

- **Presentation attacks (photo/video spoofing)** — a known limitation, documented in README.md; the system has no liveness detection yet. Contributions fixing this are very welcome (see CONTRIBUTING.md).
- Vulnerabilities in third-party firmware (Hikvision, SwitchBot, Quectel Yocto image) — report those to the respective vendors.
- Attacks requiring physical access to the Pi H1 or an already-compromised LAN.

## Known limitations (by design, documented)

- No liveness / anti-spoofing detection — treat the system as a convenience layer, not a primary security barrier.
- The Hikvision door-open call uses HTTP with Digest auth on the local network.
- Security depends on your network hygiene: keep the device and cameras on an isolated VLAN and restrict ADB access.
