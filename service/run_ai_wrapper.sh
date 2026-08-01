#!/bin/bash
# /data/face_recognition/run_ai_wrapper.sh
# Runtime wrapper for Face Recognition Pipeline on Quectel Pi H1 (QCS6490)
# Called by systemd - handles: device readiness, governor, diagnostics, then launches Python
#
# Environment variables are loaded by systemd from /etc/qnn-env.conf (EnvironmentFile=)
# This script only handles runtime actions that EnvironmentFile cannot do.

set -euo pipefail

SCRIPT="/data/face_recognition/step5.py"
FASTRPC_DEV="/dev/fastrpc-cdsp"
FLAG_FILE="/data/face_recognition/.autostart_enabled"
LOG_DIR="/data/face_recognition/logs"
MAX_WAIT=30

# ─── Check autostart flag ────────────────────────────────────────────
if [ ! -f "${FLAG_FILE}" ]; then
    echo "Autostart flag not found (${FLAG_FILE}). Exiting."
    exit 0
fi

# ─── Ensure log directory ────────────────────────────────────────────
mkdir -p "${LOG_DIR}"

# ─── Diagnostics (goes to journalctl AND log file) ───────────────────
echo "=== Face Recognition Service starting ==="
echo "Date:               $(date)"
echo "User:               $(whoami)"
echo "ADSP_LIBRARY_PATH:  ${ADSP_LIBRARY_PATH:-<NOT SET>}"
echo "LD_LIBRARY_PATH:    ${LD_LIBRARY_PATH:-<NOT SET>}"
echo "XDG_RUNTIME_DIR:    ${XDG_RUNTIME_DIR:-<NOT SET>}"
echo "WAYLAND_DISPLAY:    ${WAYLAND_DISPLAY:-<NOT SET>}"
echo "Python:             $(python3 --version 2>&1)"
echo "Script:             ${SCRIPT}"

# ─── Wait for FastRPC device (DSP/NPU) ───────────────────────────────
echo "Waiting for ${FASTRPC_DEV}..."
waited=0
while [ ! -e "${FASTRPC_DEV}" ]; do
    if [ "$waited" -ge "$MAX_WAIT" ]; then
        echo "ERROR: ${FASTRPC_DEV} not available after ${MAX_WAIT}s"
        exit 1
    fi
    sleep 1
    waited=$((waited + 1))
done
echo "FastRPC device ready (waited ${waited}s)"

# ─── Verify critical QNN libraries ───────────────────────────────────
echo "Checking QNN libraries..."
for lib in /usr/lib/libQnnHtp.so \
           /usr/lib/libQnnHtpV68Stub.so \
           /usr/lib/rfsa/adsp/libQnnHtpV68Skel.so \
           /usr/lib/libQnnTFLiteDelegate.so; do
    if [ -f "$lib" ]; then
        echo "  OK: $lib"
    else
        echo "  WARNING: missing $lib"
    fi
done

# ─── Verify wrappers ─────────────────────────────────────────────────
echo "Checking wrappers..."
for wrapper in /data/face_recognition/hrnet_wrapper \
               /data/face_recognition/arcface_wrapper; do
    if [ -x "$wrapper" ]; then
        echo "  OK: $wrapper"
    else
        echo "  WARNING: missing or not executable: $wrapper"
    fi
done

# ─── CPU governor → performance ──────────────────────────────────────
echo "Setting CPU governor to performance..."
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -w "$gov" ]; then
        echo performance > "$gov" 2>/dev/null || true
    fi
done
if [ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    echo "  CPU0 governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
fi

# ─── GPU governor → performance (Adreno 643L) ────────────────────────
GPU_GOV="/sys/class/kgsl/kgsl-3d0/devfreq/governor"
if [ -w "$GPU_GOV" ]; then
    echo performance > "$GPU_GOV" 2>/dev/null || true
    echo "  GPU governor: $(cat "$GPU_GOV" 2>/dev/null || echo 'N/A')"
fi

# ─── Log rotation (simple, inline) ───────────────────────────────────
LOG_FILE="${LOG_DIR}/face_recognition.log"
MAX_LOG_SIZE=10485760
if [ -f "$LOG_FILE" ]; then
    SIZE=$(stat -c%s "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$SIZE" -gt "$MAX_LOG_SIZE" ]; then
        echo "Rotating logs (size: ${SIZE})..."
        mv -f "${LOG_FILE}.2" "${LOG_FILE}.3" 2>/dev/null || true
        mv -f "${LOG_FILE}.1" "${LOG_FILE}.2" 2>/dev/null || true
        mv -f "$LOG_FILE" "${LOG_FILE}.1"
    fi
fi

# ─── Launch Python script ────────────────────────────────────────────
echo "=== Launching ${SCRIPT} ==="
exec python3 "${SCRIPT}"
