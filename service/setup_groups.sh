#!/bin/sh
# /data/face_recognition/setup_groups.sh
# Creates missing Android GID groups required for hardware access.
# Called by setup-hw-groups.service (oneshot, runs before face-recognition).
# Idempotent - safe to run multiple times, on any Yocto image version.
#
# Uses POSIX sh (no bashisms) for maximum compatibility with minimal Yocto.

created=0
failed=0

add_group() {
    gid="$1"
    name="$2"

    # Check if GID already exists
    if grep -q ":${gid}:" /etc/group 2>/dev/null; then
        return
    fi

    # Check if group name already exists (with different GID)
    if grep -q "^${name}:" /etc/group 2>/dev/null; then
        echo "[SETUP_GROUPS] WARNING: group name ${name} exists with different GID, skipping"
        return
    fi

    # Try groupadd first (if available)
    if command -v groupadd >/dev/null 2>&1; then
        if groupadd -g "${gid}" "${name}" 2>/dev/null; then
            echo "[SETUP_GROUPS] Created group ${name} (GID ${gid}) via groupadd"
            created=$((created + 1))
            return
        fi
    fi

    # Fallback: write directly to /etc/group
    echo "${name}:x:${gid}:" >> /etc/group
    if grep -q ":${gid}:" /etc/group 2>/dev/null; then
        echo "[SETUP_GROUPS] Created group ${name} (GID ${gid}) via /etc/group"
        created=$((created + 1))
    else
        echo "[SETUP_GROUPS] ERROR: Failed to create group ${name} (GID ${gid})"
        failed=$((failed + 1))
    fi
}

# Android GID groups required for hardware access
add_group 1003 aid_graphics
add_group 1004 aid_input
add_group 1007 aid_log
add_group 1011 aid_adb
add_group 1015 aid_sdcard_rw
add_group 1028 aid_sdcard_r
add_group 3001 aid_bt_admin
add_group 3002 aid_bt
add_group 3003 aid_inet
add_group 3006 aid_bw_stats

if [ "$failed" -gt 0 ]; then
    echo "[SETUP_GROUPS] ERROR: ${failed} group(s) failed to create!"
    exit 1
elif [ "$created" -gt 0 ]; then
    echo "[SETUP_GROUPS] Created ${created} missing group(s)"
else
    echo "[SETUP_GROUPS] All required groups already exist"
fi
