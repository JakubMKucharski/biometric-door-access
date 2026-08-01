#!/usr/bin/env python3
"""
SwitchBot Lock Ultra - Access controller (daemon architecture)
================================================================
Central module managing the SwitchBot Lock Ultra.

Architecture: 4 daemons + orchestrator in a single file.

Daemons:
  DaemonBLE       – Persistent BLE connection, poll every 3s, command queue
  DaemonUnlock    – Waits for biometrics → UNLOCK via DaemonBLE
  DaemonExitMode  – 30s timer blocking unlock after door_open (not a thread)
  DaemonAutoLock  – 5min timer → own short BLE → lock

Orchestrator (SwitchBotAccessController):
  Thread-safe object with methods called from step5.py and daemon callbacks.
  Decision table: tracker/biometrics/callback → start/stop daemons.

Public API (called from step5.py):
  on_tracker_created(tracker_id)
  on_tracker_lost(tracker_id)
  on_user_recognized(user, tracker_id, score)
  stop()
  is_enabled          – property
  exit_mode_active    – property

Author: Module for the Yocto biometric system
"""

import os
import time
import yaml
import threading
from queue import PriorityQueue, Empty
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Set, Callable
from datetime import datetime
from enum import IntEnum

try:
    from .lock_crypto import LockCrypto, LockCommands, LockStatus
    from .lock_ble import LockBLE, BLEError
except ImportError:
    from lock_crypto import LockCrypto, LockCommands, LockStatus
    from lock_ble import LockBLE, BLEError


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    SHARED STATE & COMMAND QUEUE                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class CommandType(IntEnum):
    """Command types with priority (lower = higher priority)."""
    UNLOCK = 0
    LOCK = 1
    STATUS = 2


@dataclass(order=True)
class CommandRequest:
    """Command request in the priority queue."""
    priority: int
    counter: int = field(compare=True)
    command_type: CommandType = field(compare=False)
    result_event: threading.Event = field(compare=False, default_factory=threading.Event)
    result: dict = field(compare=False, default_factory=dict)


class SharedLockState:
    """
    Shared lock state - thread-safe cache.
    Updated by DaemonBLE (poll) and DaemonAutoLock (short BLE).
    Read by all daemons and the orchestrator.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._lock_state: str = 'unknown'
        self._door_state: str = 'unknown'
        self._battery: Optional[int] = None
        self._jammed: bool = False
        self._timestamp: float = 0.0

    def update(self, lock_state: str, door_state: str,
               battery: Optional[int] = None, jammed: bool = False):
        with self._lock:
            self._lock_state = lock_state
            self._door_state = door_state
            self._battery = battery
            self._jammed = jammed
            self._timestamp = time.time()

    def get(self) -> dict:
        with self._lock:
            return {
                'lock_state': self._lock_state,
                'door_state': self._door_state,
                'battery': self._battery,
                'jammed': self._jammed,
                'timestamp': self._timestamp,
            }

    @property
    def lock_state(self) -> str:
        with self._lock:
            return self._lock_state

    @property
    def door_state(self) -> str:
        with self._lock:
            return self._door_state

    @property
    def is_locked(self) -> bool:
        with self._lock:
            return self._lock_state == 'locked'

    @property
    def is_door_closed(self) -> bool:
        with self._lock:
            return self._door_state == 'closed'


class CommandQueue:
    """
    Priority command queue for DaemonBLE.
    Priority: UNLOCK (0) > LOCK (1) > STATUS (2).
    """

    def __init__(self):
        self._queue: PriorityQueue = PriorityQueue()
        self._counter: int = 0
        self._lock = threading.Lock()

    def put(self, command_type: CommandType) -> CommandRequest:
        """Adds a command to the queue. Returns a CommandRequest with an event to wait on."""
        with self._lock:
            self._counter += 1
            req = CommandRequest(
                priority=int(command_type),
                counter=self._counter,
                command_type=command_type,
            )
        self._queue.put(req)
        return req

    def get_nowait(self) -> Optional[CommandRequest]:
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def empty(self) -> bool:
        return self._queue.empty()

    def clear(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Empty:
                break


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                         BLE SESSION HELPER                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class BLESession:
    """
    Helper for managing a BLE session: connect + IV handshake + send/receive.
    Used by DaemonBLE (persistent) and DaemonAutoLock (short).
    """

    def __init__(self, ble_config: dict):
        self._mac = ble_config['mac']
        self._scan_timeout = ble_config.get('scan_timeout', 10)
        self._connect_timeout = ble_config.get('connect_timeout', 15)
        self._command_timeout = ble_config.get('command_timeout', 5)

        self._ble = LockBLE(ble_config.get('adapter_path', '/org/bluez/hci0'))
        self._crypto = LockCrypto(ble_config['key_id'], ble_config['encryption_key'])
        self._connected = False

    def connect(self) -> bool:
        """Connects to the lock and performs the IV handshake."""
        try:
            if not self._ble.scan(self._mac, self._scan_timeout):
                print("[BLE_SESSION] Scan failed")
                return False

            if not self._ble.connect(self._mac, self._connect_timeout):
                print("[BLE_SESSION] Connect failed")
                return False

            if not self._ble.enable_notify(lambda d: None):
                print("[BLE_SESSION] Enable notify failed")
                self._ble.disconnect()
                return False

            # IV handshake
            iv_cmd = self._crypto.get_iv_command()
            if not self._ble.write(iv_cmd):
                print("[BLE_SESSION] Write IV command failed")
                self._ble.disconnect()
                return False

            response = self._ble.wait_response(self._command_timeout)
            if not response or not self._crypto.set_iv(response):
                print("[BLE_SESSION] IV handshake failed")
                self._ble.disconnect()
                return False

            self._connected = True
            return True

        except BLEError as e:
            print(f"[BLE_SESSION] BLE error: {e}")
            return False
        except Exception as e:
            print(f"[BLE_SESSION] Unexpected error: {e}")
            return False

    def disconnect(self):
        try:
            self._ble.disable_notify()
            self._ble.disconnect()
        except Exception:
            pass
        self._connected = False

    def send_command(self, command_hex: str) -> Optional[bytes]:
        """Sends an encrypted command and waits for a response."""
        if not self._connected:
            return None
        try:
            encrypted = self._crypto.encrypt(command_hex)
            if not self._ble.write(encrypted):
                return None
            response = self._ble.wait_response(self._command_timeout)
            if not response:
                return None
            return self._crypto.decrypt(response)
        except Exception as e:
            print(f"[BLE_SESSION] Command error: {e}")
            return None

    def get_status(self) -> Optional[dict]:
        """Fetches and parses the lock status."""
        response = self.send_command(LockCommands.GET_INFO)
        if not response:
            return None
        return LockStatus.parse(response)

    def send_unlock(self) -> dict:
        """Sends the UNLOCK command."""
        response = self.send_command(LockCommands.UNLOCK)
        if not response:
            return {'success': False, 'error': 'no_response'}
        return {'success': len(response) > 0 and response[0] == 0x01, 'raw': response.hex()}

    def send_lock(self) -> dict:
        """Sends the LOCK command."""
        response = self.send_command(LockCommands.LOCK)
        if not response:
            return {'success': False, 'error': 'no_response'}
        return {'success': len(response) > 0 and response[0] == 0x01, 'raw': response.hex()}

    @property
    def is_connected(self) -> bool:
        return self._connected


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    DAEMON 1: BLE CONNECTION MANAGER                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class DaemonBLE(threading.Thread):
    """
    Maintains a persistent BLE connection with the lock.

    - Connect + IV handshake → initial status → orchestrator callback
    - Status poll every N seconds, updates SharedLockState
    - Executes commands from CommandQueue (UNLOCK > LOCK > STATUS)
    - Tracker debounce: 3s after the last one disappears → shutdown
    - Auto-shutdown on: lock_unlocked, door_open
    """

    def __init__(self, ble_config: dict, shared_state: SharedLockState,
                 command_queue: CommandQueue, ble_mutex: threading.Lock,
                 on_initial_status: Callable, on_shutdown: Callable,
                 params: dict):
        super().__init__(daemon=True, name="Daemon-BLE")
        self._ble_config = ble_config
        self._shared_state = shared_state
        self._command_queue = command_queue
        self._ble_mutex = ble_mutex
        self._on_initial_status = on_initial_status
        self._on_shutdown = on_shutdown
        self._poll_interval = params.get('poll_interval', 3.0)
        self._debounce_sec = params.get('debounce_sec', 3.0)

        self._stop_event = threading.Event()
        self._tracker_count = 0
        self._tracker_lock = threading.Lock()
        self._debounce_timer: Optional[threading.Timer] = None
        self._debounce_timer_lock = threading.Lock()
        self._session: Optional[BLESession] = None

    # --- Tracker management (called from orchestrator thread) ---

    def notify_tracker_added(self):
        with self._tracker_lock:
            self._tracker_count += 1
            count = self._tracker_count
        self._cancel_debounce()
        print(f"[DAEMON_BLE] Tracker added, count={count}")

    def notify_tracker_removed(self):
        with self._tracker_lock:
            self._tracker_count = max(0, self._tracker_count - 1)
            count = self._tracker_count
        print(f"[DAEMON_BLE] Tracker removed, count={count}")
        if count == 0:
            self._start_debounce()

    def request_stop(self):
        self._stop_event.set()

    # --- Main thread ---

    def run(self):
        shutdown_reason = 'unknown'
        try:
            if not self._ble_mutex.acquire(timeout=30):
                print("[DAEMON_BLE] Cannot acquire BLE mutex (timeout)")
                self._on_shutdown('ble_mutex_timeout')
                return
            try:
                shutdown_reason = self._run_inner()
            finally:
                self._ble_mutex.release()
        except Exception as e:
            print(f"[DAEMON_BLE] Fatal error: {e}")
            import traceback
            traceback.print_exc()
            shutdown_reason = f'error:{e}'
        finally:
            self._cancel_debounce()
            self._on_shutdown(shutdown_reason)

    def _run_inner(self) -> str:
        self._session = BLESession(self._ble_config)
        print("[DAEMON_BLE] Connecting...")

        if not self._session.connect():
            print("[DAEMON_BLE] Connection failed")
            return 'connect_failed'

        print("[DAEMON_BLE] Connected, getting initial status...")
        status = self._session.get_status()
        if not status or not status.get('success'):
            print("[DAEMON_BLE] Initial status failed")
            self._session.disconnect()
            return 'initial_status_failed'

        lock_state = status['lock_state']
        door_state = status['door_state']
        self._shared_state.update(lock_state, door_state,
                                  status.get('battery'), status.get('jammed', False))

        print(f"[DAEMON_BLE] Initial status: lock={lock_state}, door={door_state}, "
              f"battery={status.get('battery')}%")

        self._on_initial_status(lock_state, door_state)

        # Immediate exit conditions
        if lock_state == 'unlocked':
            print("[DAEMON_BLE] Lock unlocked - shutting down")
            self._session.disconnect()
            return 'lock_unlocked'
        if door_state == 'open':
            print("[DAEMON_BLE] Door open - shutting down")
            self._session.disconnect()
            return 'door_open'

        # Poll loop
        print(f"[DAEMON_BLE] Entering poll loop (interval={self._poll_interval}s)")
        last_activity = time.time()

        while not self._stop_event.is_set():
            # Check command queue (non-blocking)
            cmd_req = self._command_queue.get_nowait()
            if cmd_req is not None:
                self._execute_command(cmd_req)
                last_activity = time.time()
                reason = self._check_exit_conditions()
                if reason:
                    self._session.disconnect()
                    return reason
                continue

            # Poll status if interval elapsed
            now = time.time()
            if now - last_activity >= self._poll_interval:
                status = self._session.get_status()
                if status and status.get('success'):
                    self._shared_state.update(status['lock_state'], status['door_state'],
                                              status.get('battery'), status.get('jammed', False))
                else:
                    print("[DAEMON_BLE] Poll failed (BLE connection lost?)")
                    self._session.disconnect()
                    return 'poll_failed'
                last_activity = now
                reason = self._check_exit_conditions()
                if reason:
                    self._session.disconnect()
                    return reason

            self._stop_event.wait(timeout=0.1)

        print("[DAEMON_BLE] Stop event received")
        self._session.disconnect()
        return 'debounce_expired'

    # --- Command execution ---

    def _execute_command(self, cmd_req: CommandRequest):
        cmd_type = cmd_req.command_type
        print(f"[DAEMON_BLE] Executing command: {cmd_type.name}")

        try:
            if cmd_type == CommandType.UNLOCK:
                result = self._session.send_unlock()
                if result.get('success'):
                    time.sleep(0.3)
                    verify = self._session.get_status()
                    if verify and verify.get('success'):
                        self._shared_state.update(verify['lock_state'], verify['door_state'],
                                                  verify.get('battery'), verify.get('jammed', False))
                        result['verify'] = verify
                    else:
                        self._shared_state.update('unlocked', self._shared_state.door_state)
                cmd_req.result.update(result)

            elif cmd_type == CommandType.LOCK:
                result = self._session.send_lock()
                if result.get('success'):
                    time.sleep(0.3)
                    verify = self._session.get_status()
                    if verify and verify.get('success'):
                        self._shared_state.update(verify['lock_state'], verify['door_state'],
                                                  verify.get('battery'), verify.get('jammed', False))
                        result['verify'] = verify
                cmd_req.result.update(result)

            elif cmd_type == CommandType.STATUS:
                status = self._session.get_status()
                if status and status.get('success'):
                    self._shared_state.update(status['lock_state'], status['door_state'],
                                              status.get('battery'), status.get('jammed', False))
                    cmd_req.result.update(status)
                else:
                    cmd_req.result.update({'success': False, 'error': 'status_failed'})

        except Exception as e:
            print(f"[DAEMON_BLE] Command error: {e}")
            cmd_req.result.update({'success': False, 'error': str(e)})
        finally:
            cmd_req.result_event.set()

    # --- Exit conditions ---

    def _check_exit_conditions(self) -> Optional[str]:
        state = self._shared_state.get()
        if state['lock_state'] == 'unlocked':
            print("[DAEMON_BLE] Lock unlocked detected in poll")
            return 'lock_unlocked'
        if state['door_state'] == 'open':
            print("[DAEMON_BLE] Door open detected in poll")
            return 'door_open'
        return None

    # --- Debounce ---

    def _start_debounce(self):
        with self._debounce_timer_lock:
            if self._debounce_timer:
                self._debounce_timer.cancel()
            self._debounce_timer = threading.Timer(self._debounce_sec, self._on_debounce_expired)
            self._debounce_timer.daemon = True
            self._debounce_timer.start()
            print(f"[DAEMON_BLE] Debounce timer started ({self._debounce_sec}s)")

    def _cancel_debounce(self):
        with self._debounce_timer_lock:
            if self._debounce_timer:
                self._debounce_timer.cancel()
                self._debounce_timer = None

    def _on_debounce_expired(self):
        with self._tracker_lock:
            if self._tracker_count > 0:
                return
        print("[DAEMON_BLE] Debounce expired - requesting stop")
        self._stop_event.set()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    DAEMON 2: UNLOCK HANDLER                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class DaemonUnlock(threading.Thread):
    """
    Waits for the biometric signal → UNLOCK via the DaemonBLE queue.

    - Waits for _biometric_event
    - Puts UNLOCK into CommandQueue → waits for the result (timeout)
    - Max 3 attempts with jammed recovery (LOCK + UNLOCK)
    - Informs the orchestrator about the result
    """

    def __init__(self, command_queue: CommandQueue,
                 on_finished: Callable, params: dict):
        super().__init__(daemon=True, name="Daemon-Unlock")
        self._command_queue = command_queue
        self._on_finished = on_finished
        self._max_retries = params.get('max_retries', 3)
        self._command_timeout = params.get('command_timeout', 15)
        self._stop_event = threading.Event()
        self._biometric_event = threading.Event()

    def signal_biometric(self):
        self._biometric_event.set()

    def request_stop(self):
        self._stop_event.set()
        self._biometric_event.set()  # Unblock wait

    def run(self):
        success = False
        reason = 'unknown'
        try:
            reason = self._run_inner()
            success = (reason == 'unlock_success')
        except Exception as e:
            print(f"[DAEMON_UNLOCK] Fatal error: {e}")
            import traceback
            traceback.print_exc()
            reason = f'error:{e}'
        finally:
            self._on_finished(success, reason)

    def _run_inner(self) -> str:
        print("[DAEMON_UNLOCK] Waiting for biometric signal...")

        while not self._stop_event.is_set():
            self._biometric_event.wait()
            self._biometric_event.clear()

            if self._stop_event.is_set():
                return 'stopped'

            print("[DAEMON_UNLOCK] Biometric signal received - starting unlock sequence")

            for attempt in range(1, self._max_retries + 1):
                if self._stop_event.is_set():
                    return 'stopped'

                print(f"[DAEMON_UNLOCK] Unlock attempt {attempt}/{self._max_retries}")
                cmd_req = self._command_queue.put(CommandType.UNLOCK)

                if not cmd_req.result_event.wait(timeout=self._command_timeout):
                    print(f"[DAEMON_UNLOCK] Command timeout (attempt {attempt})")
                    continue

                result = cmd_req.result
                print(f"[DAEMON_UNLOCK] Result: {result}")

                if result.get('success'):
                    verify = result.get('verify', {})
                    lock_state = verify.get('lock_state', 'unknown')

                    if lock_state == 'unlocked':
                        print("[DAEMON_UNLOCK] UNLOCK SUCCESS (verified)")
                        return 'unlock_success'

                    if lock_state == 'jammed' or verify.get('jammed'):
                        print(f"[DAEMON_UNLOCK] JAMMED after unlock (attempt {attempt})")
                        if attempt < self._max_retries:
                            self._jammed_recovery()
                        continue

                    # Command OK but verification unclear
                    print(f"[DAEMON_UNLOCK] Unlock sent OK, verify state: {lock_state}")
                    return 'unlock_success'

                else:
                    error = result.get('error', 'unknown')
                    print(f"[DAEMON_UNLOCK] Unlock failed: {error} (attempt {attempt})")
                    if attempt < self._max_retries:
                        self._stop_event.wait(timeout=1.0)

            print(f"[DAEMON_UNLOCK] Max retries ({self._max_retries}) exhausted")
            return 'max_retries'

        return 'stopped'

    def _jammed_recovery(self):
        """Jammed recovery: send LOCK (retract the deadbolt) before retrying UNLOCK."""
        print("[DAEMON_UNLOCK] Jammed recovery: sending LOCK to retract bolt...")
        cmd_req = self._command_queue.put(CommandType.LOCK)
        if cmd_req.result_event.wait(timeout=self._command_timeout):
            print(f"[DAEMON_UNLOCK] Jammed recovery LOCK result: {cmd_req.result}")
        else:
            print("[DAEMON_UNLOCK] Jammed recovery LOCK timeout")
        self._stop_event.wait(timeout=1.0)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    DAEMON 3: EXIT MODE                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class DaemonExitMode:
    """
    30s timer blocking unlock after door_open is detected.

    Not a thread - a simple timer with a blocking flag.
    - activate() → blocking ON, timer start
    - reset_timer() → reset to the full duration (ONLY on biometrics)
    - Expiry → callback → the orchestrator decides what's next
    """

    def __init__(self, on_expired: Callable, params: dict):
        self._on_expired = on_expired
        self._timeout = params.get('timeout_sec', 30.0)
        self._blocking = False
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._timer_lock = threading.Lock()

    def activate(self):
        with self._lock:
            was_active = self._blocking
            self._blocking = True
        if not was_active:
            print(f"[DAEMON_EXIT] EXIT MODE ACTIVATED (timeout={self._timeout}s)")
        self._reset_timer()

    def deactivate(self):
        with self._lock:
            was_active = self._blocking
            self._blocking = False
        self._cancel_timer()
        if was_active:
            print("[DAEMON_EXIT] EXIT MODE DEACTIVATED (manual)")

    def reset_timer(self):
        with self._lock:
            if not self._blocking:
                return
        print(f"[DAEMON_EXIT] Timer reset ({self._timeout}s)")
        self._reset_timer()

    def is_blocking(self) -> bool:
        with self._lock:
            return self._blocking

    @property
    def active(self) -> bool:
        return self.is_blocking()

    def stop(self):
        self._cancel_timer()
        with self._lock:
            self._blocking = False

    def _reset_timer(self):
        with self._timer_lock:
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self._timeout, self._on_timer_expired)
            self._timer.daemon = True
            self._timer.start()

    def _cancel_timer(self):
        with self._timer_lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None

    def _on_timer_expired(self):
        with self._lock:
            self._blocking = False
        print("[DAEMON_EXIT] EXIT MODE EXPIRED")
        self._on_expired()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    DAEMON 4: AUTO-LOCK                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class DaemonAutoLock(threading.Thread):
    """
    Locks the lock 5 minutes after the last biometric recognition.

    - Timer reset ONLY by biometrics (not trackers, not daemons 1-3)
    - After expiry: own short BLE → status → lock (mutex with DaemonBLE)
    - Max 3 attempts with jammed recovery
    - After execution → shutdown
    """

    def __init__(self, ble_config: dict, shared_state: SharedLockState,
                 ble_mutex: threading.Lock, on_finished: Callable,
                 params: dict):
        super().__init__(daemon=True, name="Daemon-AutoLock")
        self._ble_config = ble_config
        self._shared_state = shared_state
        self._ble_mutex = ble_mutex
        self._on_finished = on_finished
        self._timeout = params.get('timeout_sec', 300)
        self._max_retries = params.get('max_retries', 3)
        self._stop_event = threading.Event()
        self._timer_reset_event = threading.Event()
        self._deadline = time.time() + self._timeout

    def reset_timer(self):
        self._deadline = time.time() + self._timeout
        self._timer_reset_event.set()
        print(f"[DAEMON_AUTOLOCK] Timer reset ({self._timeout}s)")

    def request_stop(self):
        self._stop_event.set()

    def run(self):
        success = False
        try:
            print(f"[DAEMON_AUTOLOCK] Started (timeout={self._timeout}s)")
            self._deadline = time.time() + self._timeout

            while not self._stop_event.is_set():
                if time.time() >= self._deadline:
                    print("[DAEMON_AUTOLOCK] Timer expired - executing auto-lock")
                    success = self._execute_lock()
                    break

                remaining = self._deadline - time.time()
                self._timer_reset_event.wait(timeout=min(remaining, 1.0))
                if self._timer_reset_event.is_set():
                    self._timer_reset_event.clear()

        except Exception as e:
            print(f"[DAEMON_AUTOLOCK] Fatal error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._on_finished(success)

    def _execute_lock(self) -> bool:
        print("[DAEMON_AUTOLOCK] Acquiring BLE mutex...")
        if not self._ble_mutex.acquire(timeout=60):
            print("[DAEMON_AUTOLOCK] Cannot acquire BLE mutex")
            return False
        try:
            return self._execute_lock_inner()
        finally:
            self._ble_mutex.release()

    def _execute_lock_inner(self) -> bool:
        session = BLESession(self._ble_config)
        print("[DAEMON_AUTOLOCK] Connecting for auto-lock...")
        if not session.connect():
            print("[DAEMON_AUTOLOCK] Connection failed")
            return False

        try:
            status = session.get_status()
            if not status or not status.get('success'):
                print("[DAEMON_AUTOLOCK] Status failed")
                return False

            lock_state = status['lock_state']
            door_state = status['door_state']
            self._shared_state.update(lock_state, door_state,
                                      status.get('battery'), status.get('jammed', False))
            print(f"[DAEMON_AUTOLOCK] Status: lock={lock_state}, door={door_state}")

            if lock_state == 'locked':
                print("[DAEMON_AUTOLOCK] Already locked - nothing to do")
                return True
            if door_state == 'open':
                print("[DAEMON_AUTOLOCK] Door open - cannot lock")
                return False

            for attempt in range(1, self._max_retries + 1):
                if self._stop_event.is_set():
                    return False

                print(f"[DAEMON_AUTOLOCK] Lock attempt {attempt}/{self._max_retries}")
                result = session.send_lock()
                if not result.get('success'):
                    print(f"[DAEMON_AUTOLOCK] Lock command failed (attempt {attempt})")
                    if attempt < self._max_retries:
                        time.sleep(1.0)
                    continue

                time.sleep(0.3)
                verify = session.get_status()
                if verify and verify.get('success'):
                    self._shared_state.update(verify['lock_state'], verify['door_state'],
                                              verify.get('battery'), verify.get('jammed', False))
                    if verify['lock_state'] == 'locked':
                        print("[DAEMON_AUTOLOCK] LOCK SUCCESS (verified)")
                        return True
                    if verify.get('jammed') or verify['lock_state'] == 'jammed':
                        print(f"[DAEMON_AUTOLOCK] JAMMED (attempt {attempt})")
                        if attempt < self._max_retries:
                            session.send_unlock()
                            time.sleep(1.0)
                        continue

                print("[DAEMON_AUTOLOCK] Lock sent OK (unverified)")
                return True

            print(f"[DAEMON_AUTOLOCK] Max retries ({self._max_retries}) exhausted")
            return False
        finally:
            session.disconnect()
            print("[DAEMON_AUTOLOCK] Disconnected")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    ORCHESTRATOR                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝


class SwitchBotAccessController:
    """
    SwitchBot Lock Ultra orchestrator.

    Thread-safe dispatcher reacting to events from step5.py and daemon callbacks.
    Manages the daemon lifecycle and decides when to start them.

    Decision table:
    ┌──────────────────────────────────┬──────────────────────────────────────────┐
    │ Event                            │ Action                                   │
    ├──────────────────────────────────┼──────────────────────────────────────────┤
    │ tracker + no cooldown + d1 off   │ start DaemonBLE                          │
    │ tracker + d1 on                  │ d1.notify_tracker_added()                │
    │ tracker + cooldown               │ remember, wait                           │
    │ tracker_lost + d1 on             │ d1.notify_tracker_removed()              │
    │ biometrics + d2 on               │ d2.signal_biometric()                    │
    │ biometrics + d3 blocking         │ d3.reset_timer()                         │
    │ biometrics + d4 on               │ d4.reset_timer()                         │
    │ d1 initial: locked+closed        │ start d2 (if d3 not blocking), d4        │
    │ d1 initial: unlocked             │ cooldown, d4                             │
    │ d1 initial: door_open            │ start d3, cooldown, d4                   │
    │ d1 shutdown: lock_unlocked       │ cooldown, stop d2                        │
    │ d1 shutdown: door_open           │ start d3, cooldown, stop d2              │
    │ d1 shutdown: debounce_expired    │ stop d2                                  │
    │ d3 expired + tracker + locked    │ start d1                                 │
    │ d3 expired + tracker + unlocked  │ cooldown                                 │
    │ cooldown expired + tracker       │ start d1                                 │
    └──────────────────────────────────┴──────────────────────────────────────────┘
    """

    def __init__(self, config: dict):
        self._config = config
        self._enabled = config.get('enabled', False)

        if not self._enabled:
            print("[SWITCHBOT] Controller DISABLED in config")
            return

        self._lock = threading.RLock()

        # BLE config
        self._ble_config = self._load_ble_config(config)
        if not self._ble_config:
            print("[SWITCHBOT] BLE config failed - disabling")
            self._enabled = False
            return

        # Params
        self._params = {
            'poll_interval': config.get('ble_poll_interval_sec', 3.0),
            'debounce_sec': config.get('tracker_debounce_sec', 3.0),
            'cooldown_sec': config.get('daemon1_cooldown_sec', 10.0),
            'unlock_max_retries': config.get('unlock_max_retries', 3),
            'unlock_command_timeout': config.get('unlock_command_timeout_sec', 15),
            'exit_mode_timeout': config.get('exit_mode_timeout_sec', 30),
            'auto_lock_timeout': config.get('auto_lock_timeout_sec', 300),
            'lock_max_retries': config.get('lock_max_retries', 3),
        }

        # Shared state & queue
        self._shared_state = SharedLockState()
        self._command_queue = CommandQueue()
        self._ble_mutex = threading.Lock()

        # Trackers
        self._active_trackers: Set[int] = set()
        self._recognized_users: Dict[int, str] = {}

        # Daemons
        self._daemon_ble: Optional[DaemonBLE] = None
        self._daemon_unlock: Optional[DaemonUnlock] = None
        self._daemon_exit: DaemonExitMode = DaemonExitMode(
            on_expired=self._on_daemon3_expired,
            params={'timeout_sec': self._params['exit_mode_timeout']}
        )
        self._daemon_autolock: Optional[DaemonAutoLock] = None

        # Cooldown
        self._cooldown_until: float = 0.0
        self._cooldown_timer: Optional[threading.Timer] = None

        # State
        self._stopped = False
        self._log_file = config.get('log_file', None)

        print(f"[SWITCHBOT] Orchestrator ENABLED (daemon architecture)")
        print(f"[SWITCHBOT]   BLE poll: {self._params['poll_interval']}s, "
              f"debounce: {self._params['debounce_sec']}s, "
              f"cooldown: {self._params['cooldown_sec']}s")
        print(f"[SWITCHBOT]   Exit mode: {self._params['exit_mode_timeout']}s, "
              f"auto-lock: {self._params['auto_lock_timeout']}s")
        print(f"[SWITCHBOT]   Unlock retries: {self._params['unlock_max_retries']}")

    # =========================================================================
    # CONFIG
    # =========================================================================

    def _load_ble_config(self, config: dict) -> Optional[dict]:
        config_path_str = config.get('config_path', 'config_switchbot.yaml')
        config_path = Path(config_path_str)
        if not config_path.exists():
            config_path = Path(__file__).parent / config_path_str
        if not config_path.exists():
            print(f"[SWITCHBOT] BLE config not found: {config_path_str}")
            return None

        try:
            with open(config_path, 'r') as f:
                ble_cfg = yaml.safe_load(f)
            return {
                'mac': ble_cfg['device']['mac_address'],
                'key_id': ble_cfg['encryption']['key_id'],
                'encryption_key': ble_cfg['encryption']['encryption_key'],
                'adapter_path': ble_cfg.get('ble', {}).get('adapter_path', '/org/bluez/hci0'),
                'scan_timeout': config.get('ble_scan_timeout_sec',
                                           ble_cfg.get('timeouts', {}).get('scan', 10)),
                'connect_timeout': config.get('ble_connect_timeout_sec',
                                              ble_cfg.get('timeouts', {}).get('connect', 15)),
                'command_timeout': config.get('ble_command_timeout_sec',
                                              ble_cfg.get('timeouts', {}).get('command', 5)),
            }
        except Exception as e:
            print(f"[SWITCHBOT] BLE config error: {e}")
            return None

    # =========================================================================
    # PUBLIC API - called from step5.py
    # =========================================================================

    def on_tracker_created(self, tracker_id: int):
        if not self._enabled or self._stopped:
            return
        with self._lock:
            self._active_trackers.add(tracker_id)
            count = len(self._active_trackers)
            print(f"[SWITCHBOT] on_tracker_created: id={tracker_id}, total={count}")

            if self._daemon_ble and self._daemon_ble.is_alive():
                self._daemon_ble.notify_tracker_added()
                return

            if time.time() < self._cooldown_until:
                print(f"[SWITCHBOT] Cooldown active ({self._cooldown_until - time.time():.1f}s left) - skipping")
                return

            self._start_daemon_ble()

    def on_tracker_lost(self, tracker_id: int):
        if not self._enabled or self._stopped:
            return
        with self._lock:
            self._active_trackers.discard(tracker_id)
            user = self._recognized_users.pop(tracker_id, None)
            count = len(self._active_trackers)

            if user:
                print(f"[SWITCHBOT] on_tracker_lost: id={tracker_id}, user={user}, remaining={count}")
            else:
                print(f"[SWITCHBOT] on_tracker_lost: id={tracker_id}, remaining={count}")

            if self._daemon_ble and self._daemon_ble.is_alive():
                self._daemon_ble.notify_tracker_removed()

    def on_user_recognized(self, user: str, tracker_id: int, score: float):
        if not self._enabled or self._stopped:
            return
        with self._lock:
            print(f"[SWITCHBOT] on_user_recognized: user={user}, tracker={tracker_id}, score={score:.3f}")
            self._log_access(f"RECOGNIZED: user={user}, tracker={tracker_id}, score={score:.3f}")
            self._recognized_users[tracker_id] = user

            if self._daemon_exit.is_blocking():
                print(f"[SWITCHBOT] Exit mode active - resetting timer (biometric from {user})")
                self._daemon_exit.reset_timer()
                self._log_access(f"EXIT_MODE: Timer reset (biometric {user})")

            if self._daemon_autolock and self._daemon_autolock.is_alive():
                self._daemon_autolock.reset_timer()

            if self._daemon_unlock and self._daemon_unlock.is_alive():
                self._daemon_unlock.signal_biometric()

    def stop(self):
        if self._stopped:
            return
        print("[SWITCHBOT] Stopping orchestrator...")
        self._stopped = True

        with self._lock:
            self._cancel_cooldown_timer()
            self._daemon_exit.stop()

            if self._daemon_ble and self._daemon_ble.is_alive():
                self._daemon_ble.request_stop()
                self._daemon_ble.join(timeout=5.0)
            if self._daemon_unlock and self._daemon_unlock.is_alive():
                self._daemon_unlock.request_stop()
                self._daemon_unlock.join(timeout=3.0)
            if self._daemon_autolock and self._daemon_autolock.is_alive():
                self._daemon_autolock.request_stop()
                self._daemon_autolock.join(timeout=3.0)

        print("[SWITCHBOT] Orchestrator stopped")

    @property
    def is_enabled(self) -> bool:
        return self._enabled and not self._stopped

    @property
    def exit_mode_active(self) -> bool:
        return self._daemon_exit.is_blocking()

    # =========================================================================
    # DAEMON LIFECYCLE
    # =========================================================================

    def _start_daemon_ble(self):
        if self._daemon_ble and self._daemon_ble.is_alive():
            print("[SWITCHBOT] Daemon BLE already running")
            return

        self._command_queue.clear()
        self._daemon_ble = DaemonBLE(
            ble_config=self._ble_config,
            shared_state=self._shared_state,
            command_queue=self._command_queue,
            ble_mutex=self._ble_mutex,
            on_initial_status=self._on_daemon1_initial_status,
            on_shutdown=self._on_daemon1_shutdown,
            params={
                'poll_interval': self._params['poll_interval'],
                'debounce_sec': self._params['debounce_sec'],
            }
        )
        for _ in self._active_trackers:
            self._daemon_ble.notify_tracker_added()
        self._daemon_ble.start()
        print("[SWITCHBOT] Daemon BLE started")

    def _start_daemon_unlock(self):
        if self._daemon_unlock and self._daemon_unlock.is_alive():
            print("[SWITCHBOT] Daemon Unlock already running")
            return
        if self._daemon_exit.is_blocking():
            print("[SWITCHBOT] Exit mode blocking - Daemon Unlock NOT started")
            return

        self._daemon_unlock = DaemonUnlock(
            command_queue=self._command_queue,
            on_finished=self._on_daemon2_finished,
            params={
                'max_retries': self._params['unlock_max_retries'],
                'command_timeout': self._params['unlock_command_timeout'],
            }
        )
        self._daemon_unlock.start()
        print("[SWITCHBOT] Daemon Unlock started")

    def _start_daemon_autolock(self):
        if self._daemon_autolock and self._daemon_autolock.is_alive():
            return
        self._daemon_autolock = DaemonAutoLock(
            ble_config=self._ble_config,
            shared_state=self._shared_state,
            ble_mutex=self._ble_mutex,
            on_finished=self._on_daemon4_finished,
            params={
                'timeout_sec': self._params['auto_lock_timeout'],
                'max_retries': self._params['lock_max_retries'],
            }
        )
        self._daemon_autolock.start()
        print("[SWITCHBOT] Daemon Auto-lock started")

    def _stop_daemon_unlock(self):
        if self._daemon_unlock and self._daemon_unlock.is_alive():
            self._daemon_unlock.request_stop()
            self._daemon_unlock = None

    # =========================================================================
    # DAEMON CALLBACKS
    # =========================================================================

    def _on_daemon1_initial_status(self, lock_state: str, door_state: str):
        if self._stopped:
            return
        with self._lock:
            print(f"[SWITCHBOT] Daemon BLE initial status: lock={lock_state}, door={door_state}")
            self._log_access(f"BLE_STATUS: lock={lock_state}, door={door_state}")

            self._start_daemon_autolock()

            if lock_state == 'locked' and door_state == 'closed':
                self._start_daemon_unlock()
            elif door_state == 'open':
                print("[SWITCHBOT] Door open → activating exit mode")
                self._daemon_exit.activate()
                self._log_access("EXIT_MODE: Activated (initial status: door open)")
            elif lock_state == 'unlocked':
                print("[SWITCHBOT] Lock already unlocked → cooldown")

    def _on_daemon1_shutdown(self, reason: str):
        if self._stopped:
            return
        with self._lock:
            print(f"[SWITCHBOT] Daemon BLE shutdown: {reason}")
            self._log_access(f"BLE_SHUTDOWN: {reason}")
            self._daemon_ble = None

            if reason == 'lock_unlocked':
                self._set_cooldown()
                self._stop_daemon_unlock()

            elif reason == 'door_open':
                if not self._daemon_exit.is_blocking():
                    self._daemon_exit.activate()
                    self._log_access("EXIT_MODE: Activated (BLE detected door open)")
                self._set_cooldown()
                self._stop_daemon_unlock()

            elif reason == 'debounce_expired':
                self._stop_daemon_unlock()

            elif reason in ('connect_failed', 'initial_status_failed', 'poll_failed'):
                self._stop_daemon_unlock()
                if self._active_trackers:
                    print(f"[SWITCHBOT] BLE failed ({reason}) but trackers exist - will retry")
                    self._set_cooldown(5.0)
            else:
                self._stop_daemon_unlock()

    def _on_daemon2_finished(self, success: bool, reason: str):
        if self._stopped:
            return
        with self._lock:
            print(f"[SWITCHBOT] Daemon Unlock finished: success={success}, reason={reason}")
            self._log_access(f"UNLOCK_RESULT: success={success}, reason={reason}")
            self._daemon_unlock = None
            if success:
                self._log_access("UNLOCKED")

    def _on_daemon3_expired(self):
        if self._stopped:
            return
        with self._lock:
            print("[SWITCHBOT] Exit mode expired")
            self._log_access("EXIT_MODE: Expired")

            has_trackers = len(self._active_trackers) > 0
            state = self._shared_state.get()

            if has_trackers and state['lock_state'] == 'locked' and state['door_state'] == 'closed':
                print("[SWITCHBOT] Post-exit: tracker active, locked+closed → starting Daemon BLE")
                self._start_daemon_ble()
            elif has_trackers and state['lock_state'] == 'unlocked':
                print("[SWITCHBOT] Post-exit: lock unlocked → cooldown")
                self._set_cooldown()
            elif has_trackers:
                print("[SWITCHBOT] Post-exit: tracker active, state unknown → starting Daemon BLE")
                self._start_daemon_ble()
            else:
                print("[SWITCHBOT] Post-exit: no trackers → auto-lock counting")

    def _on_daemon4_finished(self, success: bool):
        if self._stopped:
            return
        with self._lock:
            print(f"[SWITCHBOT] Daemon Auto-lock finished: success={success}")
            self._log_access(f"AUTOLOCK_RESULT: success={success}")
            self._daemon_autolock = None

    # =========================================================================
    # COOLDOWN
    # =========================================================================

    def _set_cooldown(self, duration: Optional[float] = None):
        if duration is None:
            duration = self._params['cooldown_sec']
        self._cooldown_until = time.time() + duration
        print(f"[SWITCHBOT] Cooldown set ({duration}s)")

        self._cancel_cooldown_timer()
        self._cooldown_timer = threading.Timer(duration, self._on_cooldown_expired)
        self._cooldown_timer.daemon = True
        self._cooldown_timer.start()

    def _cancel_cooldown_timer(self):
        if self._cooldown_timer:
            self._cooldown_timer.cancel()
            self._cooldown_timer = None

    def _on_cooldown_expired(self):
        if self._stopped:
            return
        with self._lock:
            self._cooldown_timer = None
            if not self._active_trackers:
                print("[SWITCHBOT] Cooldown expired - no trackers")
                return
            if self._daemon_exit.is_blocking():
                print("[SWITCHBOT] Cooldown expired - exit mode still active")
                return
            if self._daemon_ble and self._daemon_ble.is_alive():
                print("[SWITCHBOT] Cooldown expired - Daemon BLE already running")
                return
            print("[SWITCHBOT] Cooldown expired - trackers present, starting Daemon BLE")
            self._start_daemon_ble()

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _log_access(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] [SWITCHBOT] {message}"
        if self._log_file:
            try:
                log_dir = os.path.dirname(self._log_file)
                if log_dir and not os.path.exists(log_dir):
                    os.makedirs(log_dir, exist_ok=True)
                with open(self._log_file, 'a') as f:
                    f.write(log_line + '\n')
            except Exception as e:
                print(f"[SWITCHBOT] Warning: Failed to write log: {e}")
