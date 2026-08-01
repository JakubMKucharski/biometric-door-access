#!/usr/bin/env python3
"""
Door Access Controller - Peripheral control module for the biometric system.

=============================================================================
                              FUNCTIONALITY
=============================================================================

1. BUTTON BACKLIGHT
   - Turns on when any tracker appears (face in frame)
   - Turns off when all trackers disappear
   - Protects against flickering with unstable trackers

2. DOOR OPEN SIGNAL
   - Sent after a user is recognized
   - 5s lockout from the moment all trackers disappear
   - Triggers: LED + sound in the Hikvision camera

3. LOGGING
   - Door openings: user, score, date/time
   - Camera errors: time of no response
   - To file + stdout

4. EVENT FLAG MANAGER (NEW ARCHITECTURE)
   - Flags represent the "desired state"
   - The worker realizes it with rate limiting (min 1s between requests)
   - Mutual cancellation: ON cancels a pending OFF and vice versa
   - Unlimited retry on errors
   - Priorities: ON > DOOR > OFF

=============================================================================
                           USAGE IN THE PROJECT
=============================================================================

from door_access_controller import DoorAccessController

# Initialization (once at application startup)
door_controller = DoorAccessController(
    camera_ip="192.168.1.64",
    username="admin",
    password="your_password",
    log_file="access_log.txt"
)

# In the face recognition loop:
door_controller.on_tracker_active(tracker_id)      # When a tracker appears
door_controller.on_tracker_lost(tracker_id)        # When a tracker disappears
door_controller.on_user_recognized(user, tid, score)  # When a user is recognized

# On application shutdown:
door_controller.shutdown()

=============================================================================
"""

import requests
from requests.auth import HTTPDigestAuth
import time
import json
import threading
import os
from datetime import datetime
from typing import Optional, Set, Callable, Tuple


# ============================================================================
# ACCESS LOGGER
# ============================================================================

class AccessLogger:
    """
    Logger for access events.

    Logs to file and stdout:
    - Door openings (user, score)
    - Camera communication errors
    """

    def __init__(self, log_file: Optional[str] = None):
        self.log_file = log_file
        self._lock = threading.Lock()

        if log_file:
            # Create the directory if it doesn't exist
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)

    def _write(self, message: str):
        """Write to file and stdout."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"

        print(line)

        if self.log_file:
            with self._lock:
                try:
                    with open(self.log_file, 'a') as f:
                        f.write(line + "\n")
                except Exception as e:
                    print(f"[LOG-ERROR] Cannot write to {self.log_file}: {e}")

    def log_door_opened(self, user_name: str, score: float):
        """Log a door opening."""
        self._write(f"DOOR OPENED: {user_name} (score={score:.3f})")

    def log_backlight(self, state: bool):
        """Log a backlight change."""
        state_str = "ON" if state else "OFF"
        self._write(f"BACKLIGHT: {state_str}")

    def log_error(self, message: str):
        """Log an error."""
        self._write(f"ERROR: {message}")


# ============================================================================
# CAMERA EVENT MANAGER (NEW ARCHITECTURE)
# ============================================================================

class CameraEventManager:
    """
    Manages Hikvision camera events through a flag system.

    Architecture:
    - Flags represent the "desired state" (what we want to achieve)
    - A worker thread realizes it with rate limiting (min 1s between requests)
    - Mutual cancellation: ON cancels a pending OFF and vice versa
    - Unlimited retry on errors (the flag stays set)
    - Skip if current_state already matches the flag

    Priorities (the worker checks in this order):
    1. backlight_on  - highest
    2. door_open     - medium
    3. backlight_off - lowest

    Door open timeout: 10s - if the flag waits longer, it gets cancelled
    """

    def __init__(
        self,
        camera_ip: str,
        username: str,
        password: str,
        min_request_interval: float = 1.0,
        idle_check_interval: float = 0.1,
        door_open_timeout: float = 10.0,
        door_cooldown_after_all_lost: float = 5.0,
        on_error: Optional[Callable[[str], None]] = None,
        on_door_opened: Optional[Callable[[str, float], None]] = None,
        on_backlight_changed: Optional[Callable[[bool], None]] = None,
    ):
        """
        Args:
            camera_ip: Hikvision camera IP address
            username: Username
            password: Password
            min_request_interval: Min. time between requests (s)
            idle_check_interval: Flag check interval when there are no events (s)
            door_open_timeout: Max wait time for the door_open flag (s)
            door_cooldown_after_all_lost: Door open lockout after trackers disappear (s)
            on_error: Callback on error
            on_door_opened: Callback on door open
            on_backlight_changed: Callback on backlight change
        """
        self.camera_ip = camera_ip
        self.username = username
        self.password = password

        # URLs
        self.backlight_url = f"https://{camera_ip}/ISAPI/VideoIntercom/SubModuleBacklight?format=json"
        self.door_url = f"http://{camera_ip}/ISAPI/AccessControl/RemoteControl/door/1"
        self.door_payload = "<RemoteControlDoor><cmd>open</cmd></RemoteControlDoor>"

        # Timing
        self.min_request_interval = min_request_interval
        self.idle_check_interval = idle_check_interval
        self.door_open_timeout = door_open_timeout
        self.door_cooldown_after_all_lost = door_cooldown_after_all_lost

        # Callbacks
        self.on_error = on_error
        self.on_door_opened = on_door_opened
        self.on_backlight_changed = on_backlight_changed

        # === FLAGS (desired state) ===
        self._lock = threading.Lock()
        self._flag_backlight_on = False
        self._flag_backlight_off = False
        self._flag_door_open = False
        self._door_open_info: Optional[Tuple[str, float, float]] = None  # (user, score, timestamp)

        # === CURRENT STATE (confirmed by camera) ===
        self._backlight_state: Optional[bool] = None  # True/False/None (unknown)

        # === DOOR OPEN SESSION TRACKING ===
        self._door_opened_in_session = False  # Whether the door was opened in this tracker session
        self._all_trackers_lost_time: Optional[float] = None  # When all trackers disappeared

        # === WORKER ===
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="CameraEventWorker")
        self._worker.start()

        # === STATS ===
        self.stats = {
            'backlight_on_sent': 0,
            'backlight_off_sent': 0,
            'door_open_sent': 0,
            'errors': 0,
        }

        # Disable SSL warnings
        requests.packages.urllib3.disable_warnings()

        print(f"[CAM-EVENT] Manager initialized for {camera_ip}")
        print(f"[CAM-EVENT] Rate limit: {min_request_interval}s, idle poll: {idle_check_interval}s")
        print(f"[CAM-EVENT] Door timeout: {door_open_timeout}s, cooldown: {door_cooldown_after_all_lost}s")

    # =========================================================================
    # PUBLIC API - Flag Setters (with mutual cancellation)
    # =========================================================================

    def set_backlight_on(self):
        """
        Set the flag: we want to turn the backlight on.
        Cancels a pending OFF if it was set.
        """
        with self._lock:
            was_off_pending = self._flag_backlight_off
            self._flag_backlight_on = True
            self._flag_backlight_off = False  # Cancel pending OFF

        if was_off_pending:
            print(f"[CAM-EVENT] Backlight ON requested - cancelled pending OFF")
        else:
            print(f"[CAM-EVENT] Backlight ON requested")

    def set_backlight_off(self):
        """
        Set the flag: we want to turn the backlight off.
        Cancels a pending ON if it was set.
        """
        with self._lock:
            was_on_pending = self._flag_backlight_on
            self._flag_backlight_off = True
            self._flag_backlight_on = False  # Cancel pending ON

        if was_on_pending:
            print(f"[CAM-EVENT] Backlight OFF requested - cancelled pending ON")
        else:
            print(f"[CAM-EVENT] Backlight OFF requested")

    def set_door_open(self, user_name: str, score: float) -> bool:
        """
        Set the flag: we want to open the door for a user.

        Returns:
            True if the request was accepted, False if blocked
        """
        with self._lock:
            now = time.time()

            # Check if the door was already opened in this session
            if self._door_opened_in_session:
                print(f"[CAM-EVENT] Door open BLOCKED: already opened in this session")
                return False

            # Check the cooldown since all trackers disappeared
            if self._all_trackers_lost_time is not None:
                time_since_lost = now - self._all_trackers_lost_time
                if time_since_lost < self.door_cooldown_after_all_lost:
                    print(f"[CAM-EVENT] Door open BLOCKED: cooldown {time_since_lost:.1f}s < {self.door_cooldown_after_all_lost}s")
                    return False

            # Accept the request
            self._flag_door_open = True
            self._door_open_info = (user_name, score, now)
            print(f"[CAM-EVENT] Door OPEN requested for {user_name} (score={score:.3f})")
            return True

    def on_tracker_active(self):
        """
        Call when a tracker is active.
        Resets the cooldown and session state if trackers came back.
        """
        with self._lock:
            if self._all_trackers_lost_time is not None:
                print(f"[CAM-EVENT] Trackers returned - resetting cooldown")
            self._all_trackers_lost_time = None

    def on_all_trackers_lost(self):
        """
        Call when all trackers disappear.
        Starts the cooldown and resets the session.
        """
        with self._lock:
            self._all_trackers_lost_time = time.time()
            if self._door_opened_in_session:
                print(f"[CAM-EVENT] All trackers lost - resetting door session (was opened)")
            self._door_opened_in_session = False

    # =========================================================================
    # WORKER LOOP
    # =========================================================================

    def _worker_loop(self):
        """
        Main worker loop.

        - Checks flags by priority: ON > DOOR > OFF
        - Executes the request and clears the flag on success
        - On error, keeps the flag (retry in the next cycle)
        - After execution waits min_request_interval
        - When there are no flags, checks every idle_check_interval
        """
        print(f"[CAM-EVENT] Worker started")

        while self._running:
            action = self._get_next_action()

            if action:
                success = self._execute_action(action)

                if success:
                    self._clear_flag(action)
                # else: the flag stays, retry in the next cycle

                # Wait between requests
                time.sleep(self.min_request_interval)
            else:
                # Idle - check more frequently for new flags
                time.sleep(self.idle_check_interval)

        print(f"[CAM-EVENT] Worker stopped")

    def _get_next_action(self) -> Optional[str]:
        """
        Return the next action to execute (by priority).

        Priorities:
        1. backlight_on
        2. door_open (with timeout check)
        3. backlight_off

        Returns:
            'backlight_on', 'door_open', 'backlight_off' or None
        """
        with self._lock:
            # Priority 1: Backlight ON
            if self._flag_backlight_on:
                # Skip if already on
                if self._backlight_state == True:
                    print(f"[CAM-EVENT] Backlight ON skip - already ON")
                    self._flag_backlight_on = False
                    return None
                return 'backlight_on'

            # Priority 2: Door open
            if self._flag_door_open:
                # Check the timeout
                if self._door_open_info:
                    user, score, timestamp = self._door_open_info
                    age = time.time() - timestamp
                    if age > self.door_open_timeout:
                        print(f"[CAM-EVENT] Door open TIMEOUT after {age:.1f}s - cancelling")
                        self._flag_door_open = False
                        self._door_open_info = None
                        return None
                return 'door_open'

            # Priority 3: Backlight OFF
            if self._flag_backlight_off:
                # Skip if already off
                if self._backlight_state == False:
                    print(f"[CAM-EVENT] Backlight OFF skip - already OFF")
                    self._flag_backlight_off = False
                    return None
                return 'backlight_off'

            return None

    def _execute_action(self, action: str) -> bool:
        """
        Execute an action (HTTP request to the camera).

        Returns:
            True on success, False on error (retry later)
        """
        if action == 'backlight_on':
            return self._execute_backlight(True)
        elif action == 'backlight_off':
            return self._execute_backlight(False)
        elif action == 'door_open':
            return self._execute_door_open()
        else:
            print(f"[CAM-EVENT] Unknown action: {action}")
            return True  # Clear unknown flag

    def _clear_flag(self, action: str):
        """Clear the flag after successful execution."""
        with self._lock:
            if action == 'backlight_on':
                self._flag_backlight_on = False
            elif action == 'backlight_off':
                self._flag_backlight_off = False
            elif action == 'door_open':
                self._flag_door_open = False
                self._door_open_info = None

    # =========================================================================
    # HTTP REQUESTS
    # =========================================================================

    def _execute_backlight(self, state: bool) -> bool:
        """Execute a backlight change request."""
        mode = "on" if state else "off"

        payload = json.dumps({
            "backlightMode": mode,
            "customBacklightTime": {},
            "hostSyncEnabled": True
        })

        headers = {
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "X-Requested-With": "XMLHttpRequest"
        }

        try:
            response = requests.put(
                self.backlight_url,
                data=payload,
                headers=headers,
                auth=HTTPDigestAuth(self.username, self.password),
                verify=False,
                timeout=10
            )

            if response.status_code == 200:
                with self._lock:
                    self._backlight_state = state

                print(f"[CAM-EVENT] Backlight {mode.upper()} - SUCCESS")

                if state:
                    self.stats['backlight_on_sent'] += 1
                else:
                    self.stats['backlight_off_sent'] += 1

                if self.on_backlight_changed:
                    self.on_backlight_changed(state)

                return True
            else:
                self.stats['errors'] += 1
                error_msg = f"Backlight {mode} failed: HTTP {response.status_code}"
                print(f"[CAM-EVENT] {error_msg}")
                if self.on_error:
                    self.on_error(error_msg)
                return False

        except requests.exceptions.Timeout:
            self.stats['errors'] += 1
            error_msg = f"Backlight {mode} timeout"
            print(f"[CAM-EVENT] {error_msg}")
            if self.on_error:
                self.on_error(error_msg)
            return False
        except requests.exceptions.ConnectionError as e:
            self.stats['errors'] += 1
            error_msg = f"Backlight {mode} connection error"
            print(f"[CAM-EVENT] {error_msg}: {e}")
            if self.on_error:
                self.on_error(error_msg)
            return False
        except Exception as e:
            self.stats['errors'] += 1
            error_msg = f"Backlight {mode} error: {e}"
            print(f"[CAM-EVENT] {error_msg}")
            if self.on_error:
                self.on_error(error_msg)
            return False

    def _execute_door_open(self) -> bool:
        """Execute a door open request."""
        with self._lock:
            if self._door_open_info is None:
                print(f"[CAM-EVENT] Door open - no info (race condition?)")
                return True  # Clear flag anyway

            user_name, score, _ = self._door_open_info

        print(f"[CAM-EVENT] Door OPEN executing for {user_name} (score={score:.3f})")

        try:
            with requests.Session() as s:
                s.auth = HTTPDigestAuth(self.username, self.password)
                s.headers.update({'Content-Type': 'application/xml'})

                start_time = time.time()
                response = s.put(self.door_url, data=self.door_payload, timeout=5)
                elapsed = time.time() - start_time

                if response.status_code == 200:
                    with self._lock:
                        self._door_opened_in_session = True

                    self.stats['door_open_sent'] += 1
                    print(f"[CAM-EVENT] *** DOOR OPENED *** for {user_name} (score={score:.3f}, {elapsed:.3f}s)")

                    if self.on_door_opened:
                        self.on_door_opened(user_name, score)

                    return True
                else:
                    self.stats['errors'] += 1
                    error_msg = f"Door open failed: HTTP {response.status_code}"
                    print(f"[CAM-EVENT] {error_msg}")
                    if self.on_error:
                        self.on_error(error_msg)
                    return False

        except requests.exceptions.Timeout:
            self.stats['errors'] += 1
            error_msg = "Door open timeout"
            print(f"[CAM-EVENT] {error_msg}")
            if self.on_error:
                self.on_error(error_msg)
            return False
        except requests.exceptions.ConnectionError as e:
            self.stats['errors'] += 1
            error_msg = f"Door open connection error"
            print(f"[CAM-EVENT] {error_msg}: {e}")
            if self.on_error:
                self.on_error(error_msg)
            return False
        except Exception as e:
            self.stats['errors'] += 1
            error_msg = f"Door open error: {e}"
            print(f"[CAM-EVENT] {error_msg}")
            if self.on_error:
                self.on_error(error_msg)
            return False

    # =========================================================================
    # STARTUP / SHUTDOWN
    # =========================================================================

    def force_backlight_off(self):
        """
        Force an immediate backlight OFF (synchronously).
        Used at startup to synchronize state.
        """
        print(f"[CAM-EVENT] Forcing backlight OFF (sync)...")
        success = self._execute_backlight(False)
        if success:
            with self._lock:
                self._flag_backlight_off = False
                self._flag_backlight_on = False
        return success

    def shutdown(self):
        """Stop the manager."""
        print(f"[CAM-EVENT] Shutting down...")

        # Turn off the backlight
        self.force_backlight_off()

        # Stop the worker
        self._running = False
        self._worker.join(timeout=2.0)

        print(f"[CAM-EVENT] Shutdown complete. Stats: {self.stats}")

    def get_stats(self) -> dict:
        """Return statistics."""
        with self._lock:
            return {
                **self.stats,
                'backlight_state': self._backlight_state,
                'flag_on': self._flag_backlight_on,
                'flag_off': self._flag_backlight_off,
                'flag_door': self._flag_door_open,
                'door_session_opened': self._door_opened_in_session,
            }


# ============================================================================
# DOOR ACCESS CONTROLLER (Simplified)
# ============================================================================

class DoorAccessController:
    """
    Access controller - manages the backlight and door opening.

    Uses CameraEventManager for flag handling and rate limiting.
    Itself manages only the tracker state (source of truth).
    """

    def __init__(
        self,
        camera_ip: str,
        username: str,
        password: str,
        log_file: Optional[str] = None,
        min_request_interval: float = 1.0,
        door_cooldown_after_all_lost: float = 5.0,
        enabled: bool = True,
        # Legacy parameters (ignored in new architecture, kept for compatibility)
        backlight_min_on_time: float = 2.0,  # Ignored
        backlight_min_off_time: float = 1.0,  # Ignored
        backlight_min_request_interval: Optional[float] = None,  # Used if provided
    ):
        """
        Access controller initialization.

        Args:
            camera_ip: Hikvision camera IP address
            username: Username
            password: Password
            log_file: Path to the log file (optional)
            min_request_interval: Min. interval between requests (s)
            door_cooldown_after_all_lost: Door open lockout after trackers disappear (s)
            enabled: Whether the controller is active
            backlight_min_on_time: [IGNORED] Legacy parameter
            backlight_min_off_time: [IGNORED] Legacy parameter
            backlight_min_request_interval: Legacy name for min_request_interval
        """
        self.enabled = enabled
        self.camera_ip = camera_ip

        # Use legacy parameter name if provided
        if backlight_min_request_interval is not None:
            min_request_interval = backlight_min_request_interval

        if not enabled:
            print(f"[DOOR-ACCESS] Controller DISABLED")
            self.logger = None
            self.event_manager = None
            return

        # Logger
        self.logger = AccessLogger(log_file)

        # Event Manager
        self.event_manager = CameraEventManager(
            camera_ip=camera_ip,
            username=username,
            password=password,
            min_request_interval=min_request_interval,
            door_cooldown_after_all_lost=door_cooldown_after_all_lost,
            on_error=lambda msg: self.logger.log_error(msg),
            on_door_opened=lambda user, score: self.logger.log_door_opened(user, score),
            on_backlight_changed=lambda state: self.logger.log_backlight(state),
        )

        # Active trackers (source of truth)
        self._active_trackers: Set[int] = set()
        self._lock = threading.Lock()

        print(f"[DOOR-ACCESS] Controller initialized for camera {camera_ip}")
        print(f"[DOOR-ACCESS] Rate limit: {min_request_interval}s, cooldown: {door_cooldown_after_all_lost}s")

        # === STARTUP SYNC: Force backlight OFF to synchronize state ===
        print(f"[DOOR-ACCESS] Startup: forcing backlight OFF to sync state...")
        self.event_manager.force_backlight_off()

    def on_tracker_active(self, tracker_id: int):
        """
        Call when a tracker appears or is active.

        Sets the backlight ON flag if it's the first tracker.
        """
        if not self.enabled:
            return

        with self._lock:
            was_empty = len(self._active_trackers) == 0
            self._active_trackers.add(tracker_id)
            tracker_count = len(self._active_trackers)

        print(f"[DOOR-ACCESS][DEBUG] on_tracker_active: tracker_id={tracker_id}, was_empty={was_empty}, active_count={tracker_count}")

        # Turn the backlight on if it's the first tracker
        if was_empty:
            self.event_manager.set_backlight_on()

        # Inform the event manager that trackers are active
        self.event_manager.on_tracker_active()

    def on_tracker_lost(self, tracker_id: int):
        """
        Call when a tracker disappears.

        Sets the backlight OFF flag if it was the last tracker.
        """
        if not self.enabled:
            return

        with self._lock:
            self._active_trackers.discard(tracker_id)
            is_empty = len(self._active_trackers) == 0
            tracker_count = len(self._active_trackers)

        print(f"[DOOR-ACCESS][DEBUG] on_tracker_lost: tracker_id={tracker_id}, is_empty={is_empty}, active_count={tracker_count}")

        # Turn the backlight off if there are no more trackers
        if is_empty:
            self.event_manager.set_backlight_off()
            self.event_manager.on_all_trackers_lost()

    def on_user_recognized(self, user_name: str, tracker_id: int, score: float):
        """
        Call when a user is recognized.

        Sets the door open flag (with lockout logic).
        """
        if not self.enabled:
            return

        print(f"[DOOR-ACCESS][DEBUG] on_user_recognized: user={user_name}, tracker_id={tracker_id}, score={score:.3f}")

        # Attempt to set the door open flag
        result = self.event_manager.set_door_open(user_name, score)
        print(f"[DOOR-ACCESS][DEBUG] set_door_open result: {result}")

    def get_active_tracker_count(self) -> int:
        """Return the number of active trackers."""
        with self._lock:
            return len(self._active_trackers)

    def get_status(self) -> dict:
        """Return the full controller status."""
        if not self.enabled:
            return {'enabled': False}

        return {
            'enabled': True,
            'camera_ip': self.camera_ip,
            'active_trackers': self.get_active_tracker_count(),
            'event_manager_stats': self.event_manager.get_stats(),
        }

    def shutdown(self):
        """Shut down the controller."""
        if not self.enabled:
            return

        print("[DOOR-ACCESS] Shutting down...")
        self.event_manager.shutdown()
        print("[DOOR-ACCESS] Shutdown complete")


# ============================================================================
# TEST / DEMO
# ============================================================================

if __name__ == "__main__":
    print("Door Access Controller - Test Mode")
    print("=" * 50)

    # Simulation without a real camera
    controller = DoorAccessController(
        camera_ip="192.168.1.64",
        username="admin",
        password="test123",
        log_file="/tmp/access_test.log",
        enabled=True
    )

    print("\nSimulating tracker events...")

    # Test 1: A tracker appears
    print("\n--- Test 1: Tracker 1 appears ---")
    controller.on_tracker_active(1)
    time.sleep(0.5)

    # Test 2: User recognized
    print("\n--- Test 2: User recognized ---")
    controller.on_user_recognized("User_1", 1, 0.85)
    time.sleep(1.5)

    # Test 3: The tracker disappears
    print("\n--- Test 3: Tracker 1 lost ---")
    controller.on_tracker_lost(1)
    time.sleep(2.0)

    # Test 4: A new tracker quickly
    print("\n--- Test 4: Tracker 2 appears quickly ---")
    controller.on_tracker_active(2)
    time.sleep(0.3)
    controller.on_tracker_lost(2)
    time.sleep(0.2)
    controller.on_tracker_active(3)
    time.sleep(2.0)

    print("\n--- Final status ---")
    print(controller.get_status())

    print("\n--- Shutdown ---")
    controller.shutdown()
