# Face Recognition Pipeline — systemd Service Documentation

**Platform:** Quectel Pi H1 (Qualcomm QCS6490, Adreno 643L, Hexagon v68)  
**System:** Yocto Linux, systemd  
**Application:** main.py — face detection + HRNet landmarks + ArcFace biometrics  

---

## Table of contents

1. [Problem and context](#1-problem-and-context)
2. [Solution architecture](#2-solution-architecture)
3. [Files in the service/ folder](#3-files-in-the-service-folder)
4. [Parameterization — qnn-env.conf](#4-parameterization--qnn-envconf)
5. [Runtime wrapper — run_ai_wrapper.sh](#5-runtime-wrapper--run_ai_wrappersh)
6. [systemd unit — face-recognition.service](#6-systemd-unit--face-recognitionservice)
7. [Integration with deploy.bat](#7-integration-with-deploybat)
8. [Paths on the device](#8-paths-on-the-device)
9. [Debugging history](#9-debugging-history)
10. [Diagnostics and commands](#10-diagnostics-and-commands)
11. [FAQ — common problems](#11-faq--common-problems)

---

## 1. Problem and context

### Why this exists

The `main.py` script uses the QNN TFLite Delegate to run inference on the NPU (Hexagon HTP). When started manually via ADB shell — it works. When started as a systemd service — it does not see the NPU/GPU accelerators.

### Root cause

An ADB shell session is an **interactive login shell**. It loads `.bashrc`, `.profile`, the Qualcomm environment. Systemd deliberately **does not run any login shell** — it starts processes in a clean, minimal environment. The missing variables (especially `ADSP_LIBRARY_PATH`) mean FastRPC cannot find the skeleton libraries on the Hexagon, resulting in a silent fallback to CPU or error 1008 (`QNN_COMMON_ERROR_INCOMPATIBLE_BINARIES`).

An additional historical problem: the variable `XDG_RUNTIME_DIR=/run/user/0` (set by some systemd versions) overrode the value set in Python code via `os.environ.setdefault()`. The `/run/user/0/` directory does not exist on this device. GStreamer GL looked for the Wayland socket in that directory → NULL EGL display → SIGSEGV in the `gstglcontext` thread → crash loop every ~16s.

### Solution

A three-layer architecture instead of a single wrapper with exports. Separation of configuration (variables) from runtime logic (waits, governor) from the service definition (systemd unit).

---

## 2. Solution architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         systemd                                     │
│                                                                     │
│  1. Reads EnvironmentFile=/etc/qnn-env.conf                         │
│     → loads ADSP_LIBRARY_PATH, LD_LIBRARY_PATH, WAYLAND_DISPLAY     │
│                                                                     │
│  2. ExecStartPre=/bin/mkdir -p /data/face_recognition/logs          │
│     → creates the log directory BEFORE opening the file for writing │
│                                                                     │
│  3. ExecStart=/data/face_recognition/run_ai_wrapper.sh              │
│     → runs the wrapper (env variables already in the process)       │
│                                                                     │
│  4. StandardOutput=append:/.../face_recognition.log                 │
│     → stdout/stderr of the wrapper and Python → log file            │
└─────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    run_ai_wrapper.sh                                 │
│                                                                     │
│  1. Checks the autostart flag (.autostart_enabled)                  │
│  2. Diagnostics: prints all variables to the log                    │
│  3. Waits for /dev/fastrpc-cdsp (max 30s)                           │
│  4. Verifies the presence of QNN libraries and C wrappers           │
│  5. CPU governor → performance (all cores)                          │
│  6. GPU governor → performance (Adreno)                             │
│  7. Log rotation (if >10MB)                                         │
│  8. exec python3 main.py ← replaces the wrapper process            │
└─────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       main.py                                      │
│                                                                     │
│  Pipeline A: Display (split-view) + H.264 via GStreamer             │
│  Pipeline B: ML Inference (face detection on HTP via TFLite)        │
│  Pipeline C: HRNet Landmarks + ArcFace Alignment (C wrappers)       │
│  Pipeline D: ArcFace Biometric (embedding + matching)               │
│                                                                     │
│  The Python process PID = Main PID visible in systemctl status      │
│  (thanks to exec in the wrapper)                                    │
└─────────────────────────────────────────────────────────────────────┘
```

### Why three layers, not one wrapper

| Aspect | Wrapper with exports (old) | EnvironmentFile + Wrapper (new) |
|--------|---------------------------|----------------------------------|
| Changing the SDK path | Editing a bash script | Editing a single .conf file |
| Inspecting the variables | `grep export wrapper.sh` | `systemctl show ... --property=Environment` |
| Runtime actions (governor, wait) | Mixed with configuration | Separate wrapper, clean separation of concerns |
| Updating the .service | Regeneration from .bat | Push of a ready file from the `service/` folder |

---

## 3. Files in the service/ folder

```
service/
├── qnn-env.conf                 → /etc/qnn-env.conf
├── run_ai_wrapper.sh            → /data/face_recognition/run_ai_wrapper.sh
└── face-recognition.service     → /etc/systemd/system/face-recognition.service
```

Files are pushed automatically by `deploy.bat` (options 1, 10) via the `:install_service_helper` helper. Nothing needs to be done manually — the script validates the files' existence, cleans the old installation, pushes, chmods, daemon-reloads, enables.

---

## 4. Parameterization — qnn-env.conf

**Location on the device:** `/etc/qnn-env.conf`  
**Format:** `KEY=VALUE` (required by the systemd `EnvironmentFile=` directive — no `export`, no quotes around the whole line)

### Variables and their role

#### ADSP_LIBRARY_PATH

```
ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp;/usr/lib;/dsp
```

The most important variable for the NPU. Qualcomm FastRPC uses it to locate the **skeleton libraries** (`.so` compiled for the Hexagon architecture, loaded directly onto the DSP). Without it FastRPC cannot load `libQnnHtpV68Skel.so` → error 1008 → silent fallback to CPU.

**Separator:** Semicolon (`;`) — a Qualcomm convention, not Linux (colon). The FastRPC parser looks for semicolons.

**Paths:**
- `/usr/lib/rfsa/adsp` — the main location of Hexagon skeletons on Yocto (this is where `libQnnHtpV68Skel.so`, `libSnpeHtpV68Skel.so` live)
- `/usr/lib` — stubs (e.g. `libQnnHtpV68Stub.so`) and the TFLite delegate
- `/dsp` — an alternative DSP firmware path

#### LD_LIBRARY_PATH

```
LD_LIBRARY_PATH=/usr/lib:/usr/local/lib:/usr/lib/rfsa/adsp
```

The standard Linux dynamic linker variable. Indicates where to look for `.so` files loaded via `dlopen()`. Needed for:
- `libQnnHtp.so` — HTP backend
- `libQnnTFLiteDelegate.so` — TFLite delegate (configured in `config.yaml` as `delegate_path`)
- `libcdsprpc.so` — the FastRPC library (communication with the Hexagon)

**Separator:** Colon (`:`) — standard Linux.

#### PYTHONUNBUFFERED

```
PYTHONUNBUFFERED=1
```

Disables Python stdout/stderr buffering. Without it, logs appear with a large delay (Python buffers 8KB blocks). Set to `1` = immediate write of each line → `tail -f` and `journalctl -f` work in real time.

#### HOME

```
HOME=/home/root
```

Systemd sets `HOME=/root` by default. On this device root's home is `/home/root`. Some Python and GStreamer libraries look for configuration files in `$HOME`.

#### XDG_RUNTIME_DIR and WAYLAND_DISPLAY

```
XDG_RUNTIME_DIR=/dev/socket/weston
WAYLAND_DISPLAY=wayland-1
```

**Critical for the GStreamer GL pipeline.** GStreamer needs the Wayland compositor socket for the EGL context (even in headless mode — pipeline A uses `waylandsink`). The Qualcomm Weston socket is at `/dev/socket/weston/wayland-1`.

**Historical bug:** Earlier .service versions did not define `XDG_RUNTIME_DIR`, so systemd set `/run/user/0/` (which does not exist on Yocto). The Python code called `os.environ.setdefault('XDG_RUNTIME_DIR', '/dev/socket/weston')`, but `setdefault()` does not override an existing value. Effect: SIGSEGV in the `gstglcontext` thread, crash loop every ~16s. Fix: setting it explicitly in the env file, which is loaded **before** the process starts.

### When to edit this file

- **QAIRT SDK upgrade** — library paths will change (e.g. from v68 to v73)
- **DSP firmware relocation** — a new path in ADSP_LIBRARY_PATH
- **Adding new QNN libraries** — a new path in LD_LIBRARY_PATH
- **Display change** — a different WAYLAND_DISPLAY

---

## 5. Runtime wrapper — run_ai_wrapper.sh

**Location on the device:** `/data/face_recognition/run_ai_wrapper.sh`

The wrapper performs **runtime actions** that `EnvironmentFile` cannot handle (you cannot run commands in it).

### Sections and their rationale

#### Autostart flag check

```bash
if [ ! -f "${FLAG_FILE}" ]; then
    echo "Autostart flag not found. Exiting."
    exit 0
fi
```

The file `/data/face_recognition/.autostart_enabled` is a control mechanism from `deploy.bat`. Option 10 creates the flag (touch), option 11 removes it (rm). The systemd `.service` has `ConditionPathExists=` on this file, but the wrapper double-checks — a safeguard against a race condition on restart.

#### Wait for FastRPC device

```bash
while [ ! -e "/dev/fastrpc-cdsp" ]; do
    sleep 1
done
```

After a device reboot, the FastRPC driver (`fastrpc-cdsp`) may not be ready at service start (even with `After=multimedia.target`). The wrapper waits max 30s. Without it: `open(/dev/fastrpc-cdsp) → ENOENT → QNN delegate creation fails`.

#### QNN library verification

```bash
for lib in /usr/lib/libQnnHtp.so \
           /usr/lib/libQnnHtpV68Stub.so \
           /usr/lib/rfsa/adsp/libQnnHtpV68Skel.so \
           /usr/lib/libQnnTFLiteDelegate.so; do
```

Checks 4 key libraries. If one is missing — WARNING in the log (does not block startup, as this may be intentional when testing without the NPU). Logic:

| Library | Role | Where it runs |
|-----------|------|-------------|
| `libQnnHtp.so` | HTP backend — QNN API | Host (ARM CPU) |
| `libQnnHtpV68Stub.so` | Stub — call proxy to the DSP | Host (ARM CPU) |
| `libQnnHtpV68Skel.so` | Skeleton — the actual NPU code | DSP (Hexagon v68) |
| `libQnnTFLiteDelegate.so` | Delegate — the TFLite↔QNN bridge | Host (ARM CPU) |

Stub and Skel are a FastRPC pair: the stub runs on the CPU and serializes calls, the skel runs on the Hexagon and executes them. No skeletons = no NPU.

#### CPU/GPU governor → performance

```bash
echo performance > /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
echo performance > /sys/class/kgsl/kgsl-3d0/devfreq/governor
```

The QCS6490 uses the `schedutil` or `powersave` governor by default. For continuous ML inference, switching to `performance` eliminates latency spikes caused by CPU frequency ramping. The GPU governor (`kgsl-3d0` = Adreno 643L) analogously.

#### exec python3

```bash
exec python3 "${SCRIPT}"
```

`exec` replaces the wrapper process with the Python process. Without `exec` there would be two processes: bash (wrapper) as the parent, python3 as the child. With `exec`: systemd sees the Python PID directly as `MainPID` → correct `SIGTERM` behaviour on `systemctl stop`, correct reporting in `systemctl status`.

---

## 6. systemd unit — face-recognition.service

**Location on the device:** `/etc/systemd/system/face-recognition.service`

### [Unit] section

```ini
After=network.target bluetooth.target multimedia.target
Requires=bluetooth.target
```

- `After=` — start ordering. The pipeline needs the network (RTSP), Bluetooth (SwitchBot Lock), multimedia (cameras, GPU)
- `Requires=bluetooth.target` — hard requirement. Without Bluetooth the service does not start (SwitchBot Lock is an integral part of the pipeline)

```ini
ConditionPathExists=/data/face_recognition/.autostart_enabled
```

Systemd checks the condition **before** starting the service. If the file does not exist — the service does not start, without an error. An on/off mechanism controlled from `deploy.bat` (options 10/11).

```ini
StartLimitIntervalSec=300
StartLimitBurst=20
```

Restart rate limiting: max 20 restarts in 5 minutes. Once exceeded, systemd blocks the service. Protects against an endless crash loop eating the CPU. Reset: `systemctl reset-failed face-recognition`.

### [Service] section

```ini
SupplementaryGroups=1003 1004 1007 1011 1015 1028 3001 3002 3003 3006
```

A root process on Yocto/Android does not automatically have the Qualcomm groups. Without them there is no access to the GPU (`/dev/kgsl-3d0` requires group 1007), NPU (1003/1004), Bluetooth (3001/3002).

| GID | Name | Required by |
|-----|-------|---------------|
| 1003 | qcom_diag | GPU diagnostics, DSP debug |
| 1004 | input_group | Input devices |
| 1007 | graphics | Adreno GPU `/dev/kgsl-3d0` |
| 1011 | adb | ADB access |
| 1015 | sdcard_rw | SD card write |
| 1028 | sdcard_r | SD card read |
| 3001 | net_bt_admin | Bluetooth admin |
| 3002 | net_bt | Bluetooth sockets |
| 3003 | inet | Network sockets |
| 3006 | net_bw_acct | Network bandwidth |

```ini
EnvironmentFile=/etc/qnn-env.conf
```

Systemd loads the KEY=VALUE file and sets the variables in the process **before** ExecStart. It does not run a shell — the systemd parser reads the file directly.

```ini
ExecStartPre=/bin/mkdir -p /data/face_recognition/logs
```

Creates the log directory **before** systemd opens the file for writing (the `StandardOutput=append:...` directive). Without it: chicken-and-egg — systemd tries to open a file in a non-existent directory.

```ini
ExecStart=/data/face_recognition/run_ai_wrapper.sh
```

The wrapper, not Python directly. The wrapper waits for FastRPC, sets the governor, logs diagnostics, then `exec`s into Python.

```ini
Restart=always
RestartSec=3
TimeoutStopSec=15
```

- `Restart=always` — restart after any termination (crash, SIGTERM, exit code != 0)
- `RestartSec=3` — 3s pause between restarts
- `TimeoutStopSec=15` — systemd waits 15s for a graceful shutdown after SIGTERM, then SIGKILL

```ini
Nice=-10
```

Higher scheduling priority (-20 = max, 19 = min). The ML pipeline should not be preempted by background processes.

```ini
StandardOutput=append:/data/face_recognition/logs/face_recognition.log
StandardError=append:/data/face_recognition/logs/face_recognition.log
```

Stdout and stderr of the wrapper (and then Python, thanks to `exec`) → file. `append:` does not truncate the file on service restart. Logs are simultaneously visible in `journalctl -u face-recognition`.

---

## 7. Integration with deploy.bat

### Automatic installation

The `deploy.bat` script has a `:install_service_helper` helper invoked by options 1 (full setup) and 10 (enable autonomous). Procedure:

1. **Validation** — checks whether `service\face-recognition.service`, `service\qnn-env.conf`, `service\run_ai_wrapper.sh` exist in the project folder
2. **Cleanup** — stop, disable, unmask, rm old files, daemon-reload
3. **Push** — three files to the device via ADB
4. **Chmod** — `+x` on the wrapper
5. **Enable** — daemon-reload + systemctl enable
6. **Verification** — checks the presence of all three files on the device

### Variables in deploy.bat

```batch
set SERVICE_NAME=face-recognition
set SERVICE_FILE=/etc/systemd/system/%SERVICE_NAME%.service
set WORK_DIR=/data/face_recognition
set FLAG_FILE=%WORK_DIR%/.autostart_enabled
set LOG_DIR=%WORK_DIR%/logs
set QNN_ENV_FILE=/etc/qnn-env.conf
set WRAPPER_SCRIPT=%WORK_DIR%/run_ai_wrapper.sh
set SERVICE_DIR=service
```

All paths are parameterized — changing the service name or working directory only requires modifying these variables.

### Service-related menu options

| Option | Action |
|-------|----------|
| **1** (Full setup) | Wipe + push all + install service + compile + run interactive |
| **10** (Enable autonomous) | Install service + touch flag + start |
| **11** (Disable autonomous) | Stop + rm flag |
| **12** (Status) | Show service state, QNN env, wrappers, logs |

---

## 8. Paths on the device

### systemd files and configuration

| Path | Description |
|---------|------|
| `/etc/systemd/system/face-recognition.service` | systemd unit |
| `/etc/qnn-env.conf` | QNN environment variables |
| `/data/face_recognition/run_ai_wrapper.sh` | Runtime wrapper |
| `/data/face_recognition/.autostart_enabled` | Autostart control flag |
| `/data/face_recognition/logs/face_recognition.log` | Application logs |

### QNN libraries (Qualcomm, preinstalled in the Yocto image)

| Path | Role |
|---------|------|
| `/usr/lib/libQnnHtp.so` | HTP backend — QNN API |
| `/usr/lib/libQnnHtpV68Stub.so` | Stub — CPU→DSP proxy |
| `/usr/lib/rfsa/adsp/libQnnHtpV68Skel.so` | Skeleton — code on the Hexagon |
| `/usr/lib/rfsa/adsp/libSnpeHtpV68Skel.so` | SNPE skeleton |
| `/usr/lib/libQnnTFLiteDelegate.so` | TFLite→QNN delegate |
| `/usr/lib/libcdsprpc.so` | FastRPC (communication with the DSP) |

### Hardware devices

| Path | Description | Permissions |
|---------|------|-------------|
| `/dev/fastrpc-cdsp` | FastRPC to CDSP (Compute DSP) | `crw-rw-r-- system:system` |
| `/dev/fastrpc-adsp-secure` | FastRPC ADSP secure | `crw-rw-r-- system:system` |
| `/dev/fastrpc-cdsp-secure` | FastRPC CDSP secure | `crw-rw-r-- system:system` |
| `/dev/kgsl-3d0` | Adreno 643L GPU | requires group 1007 |
| `/dev/socket/weston/wayland-1` | Qualcomm Weston compositor socket | `system:video` |
| `/dev/dma_heap/` | DMA-BUF heap (ION replacement) | — |

**Note:** `/dev/ion` and `/run/user/0/` **do not exist** on this device.

---

## 9. Debugging history

### SIGSEGV crash loop (resolved)

**Problem:** The service restarted every ~16s. NRestarts growing.

**Symptoms in dmesg:**
```
comm="gstglcontext" exe="/usr/bin/python3.10" sig=11
```

**Cause:** `XDG_RUNTIME_DIR=/run/user/0` (systemd default) → GStreamer GL looked for the Wayland socket in `/run/user/0/` → NULL EGL display → SIGSEGV.

**Fix:** Explicit `XDG_RUNTIME_DIR=/dev/socket/weston` in the env file.

**Lesson:** `os.environ.setdefault()` in Python does not override an existing value. Systemd sets variables **before** the process starts, so `setdefault()` in code will not work if systemd already set the variable (even to a wrong value). Always define all required variables in `qnn-env.conf`.

### Missing hardware groups (resolved)

**Problem:** GPU and NPU unavailable despite root.

**Cause:** The Yocto/Android permission model requires explicit groups (GIDs) even for root.

**Fix:** `SupplementaryGroups=...` in the `.service`.

**Verification:** `cat /proc/<PID>/status | grep Groups`

### Surfaceless EGL (resolved — impossible, Wayland is the only path)

Tested alternatives:
- `GST_GL_WINDOW=surfaceless` + `EGL_PLATFORM=surfaceless` → Failed
- `GST_GL_WINDOW=gbm` + `EGL_PLATFORM=device` → Failed
- GStreamer 1.20.7 + Adreno EGL does not support surfaceless

The only working configuration: the Qualcomm Weston socket.

### Missing log file (resolved)

**Problem:** `StandardOutput=append:/data/face_recognition/logs/face_recognition.log` — the file was not created.

**Cause:** The `logs/` directory did not exist at the moment systemd tried to open the file. The wrapper did `mkdir -p` on stdout, but stdout was already redirected to that (non-existent) file.

**Fix:** `ExecStartPre=/bin/mkdir -p /data/face_recognition/logs` — systemd creates the directory before opening the log file.

### NPU performance under systemd (MONITORED — probably resolved)

**Previous problem:** HRNet ~37ms under systemd vs a few ms under ADB. OK:0 (all landmarks rejected). CPU ~20% vs ~9%.

**Hypothesis:** The missing `ADSP_LIBRARY_PATH` caused a silent fallback from HTP to CPU.

**Fix:** Adding `ADSP_LIBRARY_PATH` to `qnn-env.conf`. Current status after deployment: the service is stable, FastRPC logs confirm loading `libQnnHtpV68Skel.so` onto the CDSP domain.

---

## 10. Diagnostics and commands

### Service state

```bash
# Status and PID
systemctl status face-recognition --no-pager -l

# Is it active (single word output)
systemctl is-active face-recognition

# Restarts, exit code
systemctl show face-recognition -p Result -p ExecMainStatus -p NRestarts

# Loaded env variables (without digging into the logs)
systemctl show face-recognition --property=Environment
```

### Logs

```bash
# systemd journal (real-time)
journalctl -u face-recognition -f

# Log file (real-time)
tail -f /data/face_recognition/logs/face_recognition.log

# Last 30 lines
tail -30 /data/face_recognition/logs/face_recognition.log

# Search for wrapper diagnostics
grep '=== Face Recognition' /data/face_recognition/logs/face_recognition.log

# Search for performance
grep 'STATS' /data/face_recognition/logs/face_recognition.log | tail -5
```

### Process environment

```bash
# Process env variables (by PID)
cat /proc/$(pidof python3)/environ | tr '\0' '\n' | sort

# Process groups
cat /proc/$(pidof python3)/status | grep Groups

# Env comparison (ADB vs systemd)
# Terminal 1 (ADB manual):
env | sort > /tmp/env_manual.txt
# Terminal 2 (with the systemd PID):
cat /proc/<PID>/environ | tr '\0' '\n' | sort > /tmp/env_systemd.txt
diff /tmp/env_manual.txt /tmp/env_systemd.txt
```

### Hardware and DSP

```bash
# FastRPC devices
ls -la /dev/fastrpc*

# Does the process have FastRPC open
ls -l /proc/$(pidof python3)/fd | grep fastrpc

# CPU governor
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# GPU governor
cat /sys/class/kgsl/kgsl-3d0/devfreq/governor

# SIGSEGV in dmesg
dmesg | grep -E 'gstglcontext|sig=11|python3' | tail -10
```

### Service — management

```bash
# Restart
systemctl restart face-recognition

# Stop (graceful)
systemctl stop face-recognition

# Reset after exceeding the restart limit
systemctl reset-failed face-recognition

# Reload after editing the .service
systemctl daemon-reload
```

---

## 11. FAQ — common problems

**Q: I change `qnn-env.conf` on the device, but the variables do not update.**  
A: After editing the env file you must: `systemctl daemon-reload && systemctl restart face-recognition`. A plain restart without daemon-reload is not enough.

**Q: The service does not start, no errors.**  
A: Check the flag: `test -f /data/face_recognition/.autostart_enabled && echo YES || echo NO`. ConditionPathExists blocks the start silently. Create it: `touch /data/face_recognition/.autostart_enabled`.

**Q: "Start request repeated too quickly" in journalctl.**  
A: The service exceeded StartLimitBurst (20 restarts in 300s). Fix: `systemctl reset-failed face-recognition && systemctl start face-recognition`. Look for the crash cause in the logs.

**Q: Logs are empty, but the service is running.**  
A: Check whether the log directory exists: `ls -la /data/face_recognition/logs/`. If not — `ExecStartPre` did not run. Check `journalctl -u face-recognition` — the logs will always be there.

**Q: NPU fallback to CPU (slow inference).**  
A: Check in the logs whether `libQnnHtpV68Skel.so` was "Successfully opened". If not — a problem with `ADSP_LIBRARY_PATH`. Check `cat /proc/$(pidof python3)/environ | tr '\0' '\n' | grep ADSP`.

**Q: SIGSEGV in gstglcontext after a configuration change.**  
A: Most likely `XDG_RUNTIME_DIR` does not point to `/dev/socket/weston`. Check the process env. Never set it to `/run/user/0/` — it does not exist on Yocto.

**Q: Bluetooth/SwitchBot does not work under systemd.**  
A: Check the process groups: `cat /proc/<PID>/status | grep Groups`. It must contain 3001 and 3002. Also check `Requires=bluetooth.target` in the .service and `systemctl is-active bluetooth.target`.

**Q: I'm updating the QAIRT SDK from v68 to v73 — what do I change?**  
A: In `qnn-env.conf`: add the new library paths. In `run_ai_wrapper.sh`: change the names of the checked .so files (V68→V73). Everything else stays the same.
