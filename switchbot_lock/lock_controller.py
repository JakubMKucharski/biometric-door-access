#!/usr/bin/env python3
"""
SwitchBot Lock Ultra - Lock controller
======================================
Main API for controlling the lock - ready for integration with the biometric system.

Usage as a module:
    from lock_controller import LockController

    lock = LockController()
    status = lock.get_status()
    lock.unlock()
    lock.lock()

CLI usage:
    python3 lock_controller.py status
    python3 lock_controller.py lock
    python3 lock_controller.py unlock

JSON mode (for subprocess):
    python3 lock_controller.py --json status
    python3 lock_controller.py --json unlock
    python3 lock_controller.py --json lock

    Result written to: /tmp/switchbot_result.json

Author: Module for the Yocto biometric system
"""

import sys
import json
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

# Imports - support standalone and as a package
try:
    from .lock_crypto import LockCrypto, LockCommands, LockStatus
    from .lock_ble import LockBLE, BLEError
except ImportError:
    from lock_crypto import LockCrypto, LockCommands, LockStatus
    from lock_ble import LockBLE, BLEError


# Path to the JSON result file
RESULT_FILE = "/tmp/switchbot_result.json"


class LockState(Enum):
    """Lock state (matches the pySwitchbot LockStatus enum)."""
    LOCKED = "locked"
    UNLOCKED = "unlocked"
    JAMMED = "jammed"                       # display alias for locking_stop/unlocking_stop
    LOCKING = "locking"
    UNLOCKING = "unlocking"
    LOCKING_STOP = "locking_stop"           # blocked while locking
    UNLOCKING_STOP = "unlocking_stop"       # blocked while unlocking
    NOT_FULLY_LOCKED = "not_fully_locked"   # EU latch - not fully locked
    HALF_LOCKED = "half_locked"             # Lock2 EU - partially locked
    UNKNOWN = "unknown"


class DoorState(Enum):
    """Door state."""
    CLOSED = "closed"
    OPEN = "open"
    UNKNOWN = "unknown"


@dataclass
class LockInfo:
    """
    Information about the SwitchBot Lock Ultra state.
    """
    success: bool
    lock_state: LockState
    door_state: DoorState
    battery: Optional[int]
    jammed: bool = False
    calibration: bool = False
    encoder_position: Optional[int] = None
    operation_count: Optional[int] = None
    command_count: Optional[int] = None
    raw: str = ''
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """Converts to a dictionary (e.g. for JSON)."""
        return {
            'success': self.success,
            'lock_state': self.lock_state.value,
            'door_state': self.door_state.value,
            'jammed': self.jammed,
            'calibration': self.calibration,
            'battery': self.battery,
            'encoder_position': self.encoder_position,
            'operation_count': self.operation_count,
            'command_count': self.command_count,
            'raw': self.raw,
            'error': self.error
        }


class LockController:
    """
    SwitchBot Lock Ultra controller.

    Main API for integration with the biometric system.
    """

    def __init__(self, config_path: str = "config_switchbot.yaml"):
        """
        Args:
            config_path: Path to the configuration file
        """
        self.config = self._load_config(config_path)

        self.crypto = LockCrypto(
            self.config['encryption']['key_id'],
            self.config['encryption']['encryption_key']
        )

        self.ble = LockBLE(self.config['ble']['adapter_path'])
        self.mac = self.config['device']['mac_address']

        self._timeouts = self.config.get('timeouts', {
            'scan': 10, 'connect': 15, 'command': 5
        })

    def _load_config(self, path: str) -> dict:
        """Loads the YAML configuration."""
        config_path = Path(path)

        if not config_path.exists():
            script_dir = Path(__file__).parent
            config_path = script_dir / path

        if not config_path.exists():
            raise FileNotFoundError(f"Missing configuration file: {path}")

        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _connect(self) -> bool:
        """Connects to the lock and initializes the IV."""
        if not self.ble.scan(self.mac, self._timeouts['scan']):
            return False

        if not self.ble.connect(self.mac, self._timeouts['connect']):
            return False

        if not self.ble.enable_notify(lambda d: None):
            self.ble.disconnect()
            return False

        iv_cmd = self.crypto.get_iv_command()
        if not self.ble.write(iv_cmd):
            self.ble.disconnect()
            return False

        response = self.ble.wait_response(self._timeouts['command'])
        if not response or not self.crypto.set_iv(response):
            self.ble.disconnect()
            return False

        return True

    def _disconnect(self):
        """Disconnects from the lock."""
        self.ble.disable_notify()
        self.ble.disconnect()

    def _send_command(self, command_hex: str) -> Optional[bytes]:
        """
        Sends an encrypted command and waits for a response.

        Returns:
            Decrypted response or None
        """
        encrypted = self.crypto.encrypt(command_hex)

        if not self.ble.write(encrypted):
            return None

        response = self.ble.wait_response(self._timeouts['command'])
        if not response:
            return None

        return self.crypto.decrypt(response)

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def get_status(self) -> LockInfo:
        """
        Fetches the current lock status.

        Returns:
            LockInfo with information about the lock
        """
        try:
            if not self._connect():
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='Cannot connect to the lock'
                )

            response = self._send_command(LockCommands.GET_INFO)
            self._disconnect()

            if not response:
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='No response from the lock'
                )

            parsed = LockStatus.parse(response)

            if parsed['jammed']:
                lock_state = LockState.JAMMED
            elif parsed['lock_state'] in [e.value for e in LockState]:
                lock_state = LockState(parsed['lock_state'])
            else:
                lock_state = LockState.UNKNOWN

            return LockInfo(
                success=parsed['success'],
                lock_state=lock_state,
                door_state=DoorState(parsed['door_state']) if parsed['door_state'] in [e.value for e in DoorState] else DoorState.UNKNOWN,
                battery=parsed['battery'],
                jammed=parsed['jammed'],
                calibration=parsed.get('calibration', False),
                encoder_position=parsed.get('encoder_position'),
                operation_count=parsed['operation_count'],
                command_count=parsed['command_count'],
                raw=parsed['raw']
            )

        except Exception as e:
            return LockInfo(
                success=False,
                lock_state=LockState.UNKNOWN,
                door_state=DoorState.UNKNOWN,
                battery=None,
                error=str(e)
            )

    def lock(self, force: bool = False) -> bool:
        """
        Locks the lock.

        Args:
            force: False = stop at the calibration point (default, recommended)
                   True = drive to the mechanical stop (use with caution!)

        Returns:
            True if the operation succeeded
        """
        try:
            if not self._connect():
                return False

            cmd = LockCommands.LOCK_FORCE if force else LockCommands.LOCK
            response = self._send_command(cmd)
            self._disconnect()

            if response and len(response) > 0:
                return response[0] == 0x01

            return False

        except Exception:
            return False

    def unlock(self, force: bool = False) -> bool:
        """
        Unlocks the lock.

        Args:
            force: False = stop at the calibration point (default, recommended)
                   True = drive to the mechanical stop (use with caution!)

        Returns:
            True if the operation succeeded
        """
        try:
            if not self._connect():
                return False

            cmd = LockCommands.UNLOCK_FORCE if force else LockCommands.UNLOCK
            response = self._send_command(cmd)
            self._disconnect()

            if response and len(response) > 0:
                return response[0] == 0x01

            return False

        except Exception:
            return False

    def is_locked(self) -> Optional[bool]:
        """Checks whether the lock is locked."""
        status = self.get_status()

        if not status.success:
            return None

        if status.lock_state == LockState.LOCKED:
            return True
        elif status.lock_state == LockState.UNLOCKED:
            return False

        return None

    def is_door_open(self) -> Optional[bool]:
        """Checks whether the door is open."""
        status = self.get_status()

        if not status.success:
            return None

        if status.door_state == DoorState.OPEN:
            return True
        elif status.door_state == DoorState.CLOSED:
            return False

        return None

    def get_battery(self) -> Optional[int]:
        """Fetches the battery level."""
        status = self.get_status()
        return status.battery if status.success else None

    # =========================================================================
    # SMART OPERATIONS - a single BLE session for the whole operation
    # =========================================================================

    def smart_unlock(self) -> LockInfo:
        """
        Smart unlock in a SINGLE BLE session.

        Flow:
        1. Connect
        2. Fetch status
        3. If the door is open → return without action (exit_mode scenario)
        4. If already unlocked → return success
        5. If locked → send unlock → fetch verification status
        6. If jammed → return error (requires intervention)
        7. Disconnect

        NOTE: Does not unlock when the door is physically open (door_state=open).
        This is a safeguard against unlocking when someone is leaving the house.

        Returns:
            LockInfo with the current state (after the operation if one was needed)
        """
        try:
            if not self._connect():
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='Cannot connect to the lock'
                )

            # 1. Fetch the current status
            response = self._send_command(LockCommands.GET_INFO)
            if not response:
                self._disconnect()
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='No response to status'
                )

            parsed = LockStatus.parse(response)
            current_lock_state = parsed['lock_state']
            current_door_state = parsed['door_state']
            jammed = parsed['jammed']

            # 2. Decide based on state

            # Door open - do NOT unlock (exit_mode scenario)
            # Someone is leaving the house - we don't want to unlock
            if current_door_state == 'open':
                self._disconnect()
                info = self._parse_status_response(parsed, action_taken=False)
                info.success = False
                info.error = 'DOOR_OPEN: Door open - unlock blocked'
                return info

            # Already unlocked - success without action
            if current_lock_state == 'unlocked':
                self._disconnect()
                return self._parse_status_response(parsed, action_taken=False)

            # Jammed - don't try, return error
            if current_lock_state == 'jammed' or jammed:
                self._disconnect()
                info = self._parse_status_response(parsed, action_taken=False)
                info.error = 'Lock mechanically blocked (JAMMED)'
                return info

            # 3. Locked or unknown - send unlock
            cmd = LockCommands.UNLOCK
            unlock_response = self._send_command(cmd)

            if not unlock_response or len(unlock_response) == 0 or unlock_response[0] != 0x01:
                self._disconnect()
                return LockInfo(
                    success=False,
                    lock_state=LockState(current_lock_state) if current_lock_state in [e.value for e in LockState] else LockState.UNKNOWN,
                    door_state=DoorState(parsed['door_state']) if parsed['door_state'] in [e.value for e in DoorState] else DoorState.UNKNOWN,
                    battery=parsed['battery'],
                    error='Unlock command failed'
                )

            # 4. Fetch the verification status (in the same session!)
            verify_response = self._send_command(LockCommands.GET_INFO)
            self._disconnect()

            if not verify_response:
                # Unlock sent but we cannot verify
                return LockInfo(
                    success=True,  # Assume success
                    lock_state=LockState.UNLOCKED,
                    door_state=DoorState(parsed['door_state']) if parsed['door_state'] in [e.value for e in DoorState] else DoorState.UNKNOWN,
                    battery=parsed['battery'],
                    error=None
                )

            verify_parsed = LockStatus.parse(verify_response)
            return self._parse_status_response(verify_parsed, action_taken=True)

        except Exception as e:
            try:
                self._disconnect()
            except:
                pass
            return LockInfo(
                success=False,
                lock_state=LockState.UNKNOWN,
                door_state=DoorState.UNKNOWN,
                battery=None,
                error=str(e)
            )

    def smart_lock(self) -> LockInfo:
        """
        Smart lock in a SINGLE BLE session.

        Flow:
        1. Connect
        2. Fetch status
        3. If already locked → return success
        4. If the door is open → return error (cannot lock)
        5. If unlocked → send lock → fetch verification status
        6. Disconnect

        Returns:
            LockInfo with the current state (after the operation if one was needed)
        """
        try:
            if not self._connect():
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='Cannot connect to the lock'
                )

            # 1. Fetch the current status
            response = self._send_command(LockCommands.GET_INFO)
            if not response:
                self._disconnect()
                return LockInfo(
                    success=False,
                    lock_state=LockState.UNKNOWN,
                    door_state=DoorState.UNKNOWN,
                    battery=None,
                    error='No response to status'
                )

            parsed = LockStatus.parse(response)
            current_lock_state = parsed['lock_state']
            current_door_state = parsed['door_state']
            jammed = parsed['jammed']

            # 2. Decide based on state

            # Already locked - success without action
            if current_lock_state == 'locked':
                self._disconnect()
                return self._parse_status_response(parsed, action_taken=False)

            # Door open - cannot lock
            if current_door_state == 'open':
                self._disconnect()
                info = self._parse_status_response(parsed, action_taken=False)
                info.success = False
                info.error = 'Door open - cannot lock'
                return info

            # Jammed - don't try
            if current_lock_state == 'jammed' or jammed:
                self._disconnect()
                info = self._parse_status_response(parsed, action_taken=False)
                info.error = 'Lock mechanically blocked (JAMMED)'
                return info

            # 3. Unlocked - send lock
            cmd = LockCommands.LOCK
            lock_response = self._send_command(cmd)

            if not lock_response or len(lock_response) == 0 or lock_response[0] != 0x01:
                self._disconnect()
                return LockInfo(
                    success=False,
                    lock_state=LockState(current_lock_state) if current_lock_state in [e.value for e in LockState] else LockState.UNKNOWN,
                    door_state=DoorState(current_door_state) if current_door_state in [e.value for e in DoorState] else DoorState.UNKNOWN,
                    battery=parsed['battery'],
                    error='Lock command failed'
                )

            # 4. Fetch the verification status (in the same session!)
            verify_response = self._send_command(LockCommands.GET_INFO)
            self._disconnect()

            if not verify_response:
                return LockInfo(
                    success=True,
                    lock_state=LockState.LOCKED,
                    door_state=DoorState(current_door_state) if current_door_state in [e.value for e in DoorState] else DoorState.UNKNOWN,
                    battery=parsed['battery'],
                    error=None
                )

            verify_parsed = LockStatus.parse(verify_response)
            return self._parse_status_response(verify_parsed, action_taken=True)

        except Exception as e:
            try:
                self._disconnect()
            except:
                pass
            return LockInfo(
                success=False,
                lock_state=LockState.UNKNOWN,
                door_state=DoorState.UNKNOWN,
                battery=None,
                error=str(e)
            )

    def _parse_status_response(self, parsed: dict, action_taken: bool = False) -> LockInfo:
        """Parses a status response into LockInfo."""
        if parsed['jammed']:
            lock_state = LockState.JAMMED
        elif parsed['lock_state'] in [e.value for e in LockState]:
            lock_state = LockState(parsed['lock_state'])
        else:
            lock_state = LockState.UNKNOWN

        return LockInfo(
            success=parsed['success'],
            lock_state=lock_state,
            door_state=DoorState(parsed['door_state']) if parsed['door_state'] in [e.value for e in DoorState] else DoorState.UNKNOWN,
            battery=parsed['battery'],
            jammed=parsed['jammed'],
            calibration=parsed.get('calibration', False),
            encoder_position=parsed.get('encoder_position'),
            operation_count=parsed['operation_count'],
            command_count=parsed['command_count'],
            raw=parsed['raw']
        )


# =============================================================================
# CLI with JSON mode
# =============================================================================

def write_json_result(command: str, success: bool, data: dict = None, error: str = None):
    """Writes the result to a JSON file."""
    result = {
        'timestamp': datetime.now().isoformat(),
        'command': command,
        'success': success,
        'data': data or {},
        'error': error
    }

    with open(RESULT_FILE, 'w') as f:
        json.dump(result, f, indent=2)

    return result


def main():
    """Command line interface."""
    # Check JSON mode
    json_mode = '--json' in sys.argv
    if json_mode:
        sys.argv.remove('--json')

    if len(sys.argv) < 2:
        print("Usage: python3 lock_controller.py [--json] <command>")
        print()
        print("Basic commands:")
        print("  status       - Fetch lock status")
        print("  lock         - Lock the lock")
        print("  unlock       - Unlock the lock")
        print("  battery      - Check the battery")
        print()
        print("SMART commands (single BLE session - faster):")
        print("  smart_unlock - Check status and unlock if needed")
        print("  smart_lock   - Check status and lock if needed")
        print()
        print("JSON mode (--json):")
        print("  Result written to: /tmp/switchbot_result.json")
        return

    cmd = sys.argv[1].lower()

    try:
        lock = LockController()

        if cmd == 'status':
            if not json_mode:
                print("Fetching status...")

            info = lock.get_status()

            if json_mode:
                write_json_result(
                    command='status',
                    success=info.success,
                    data=info.to_dict(),
                    error=info.error
                )
            else:
                print()
                print(f"  Success:           {info.success}")
                print(f"  Lock:              {info.lock_state.value}")
                print(f"  Door:              {info.door_state.value}")
                print(f"  Jammed:            {info.jammed}")
                print(f"  Battery:           {info.battery}%")
                print(f"  Operation counter: {info.operation_count}")
                print(f"  Command counter:   {info.command_count}")
                print(f"  Raw:               {info.raw}")
                if info.error:
                    print(f"  Error:             {info.error}")

        elif cmd == 'lock':
            if not json_mode:
                print("Locking...")

            result = lock.lock()

            if json_mode:
                # After lock, fetch the status for full information
                info = lock.get_status()
                write_json_result(
                    command='lock',
                    success=result,
                    data=info.to_dict() if info.success else {},
                    error=None if result else 'Lock command failed'
                )
            else:
                if result:
                    print("✓ Lock LOCKED")
                else:
                    print("✗ Locking error")
                    sys.exit(1)

        elif cmd == 'unlock':
            if not json_mode:
                print("Unlocking...")

            result = lock.unlock()

            if json_mode:
                # After unlock, fetch the status for full information
                info = lock.get_status()
                write_json_result(
                    command='unlock',
                    success=result,
                    data=info.to_dict() if info.success else {},
                    error=None if result else 'Unlock command failed'
                )
            else:
                if result:
                    print("✓ Lock UNLOCKED")
                else:
                    print("✗ Unlocking error")
                    sys.exit(1)

        elif cmd == 'battery':
            battery = lock.get_battery()

            if json_mode:
                write_json_result(
                    command='battery',
                    success=battery is not None,
                    data={'battery': battery},
                    error=None if battery is not None else 'Cannot read battery'
                )
            else:
                if battery is not None:
                    print(f"Battery: {battery}%")
                else:
                    print("Cannot read the battery")
                    sys.exit(1)

        elif cmd == 'smart_unlock':
            # Smart unlock - single BLE session
            if not json_mode:
                print("Smart unlock (single BLE session)...")

            info = lock.smart_unlock()

            if json_mode:
                write_json_result(
                    command='smart_unlock',
                    success=info.success and info.lock_state == LockState.UNLOCKED,
                    data=info.to_dict(),
                    error=info.error
                )
            else:
                print()
                print(f"  Success: {info.success}")
                print(f"  Lock:    {info.lock_state.value}")
                print(f"  Door:    {info.door_state.value}")
                print(f"  Battery: {info.battery}%")
                if info.error:
                    print(f"  Error:   {info.error}")

                if info.lock_state == LockState.UNLOCKED:
                    print("\n✓ Lock UNLOCKED")
                else:
                    print("\n✗ Lock NOT UNLOCKED")
                    sys.exit(1)

        elif cmd == 'smart_lock':
            # Smart lock - single BLE session
            if not json_mode:
                print("Smart lock (single BLE session)...")

            info = lock.smart_lock()

            if json_mode:
                write_json_result(
                    command='smart_lock',
                    success=info.success and info.lock_state == LockState.LOCKED,
                    data=info.to_dict(),
                    error=info.error
                )
            else:
                print()
                print(f"  Success: {info.success}")
                print(f"  Lock:    {info.lock_state.value}")
                print(f"  Door:    {info.door_state.value}")
                print(f"  Battery: {info.battery}%")
                if info.error:
                    print(f"  Error:   {info.error}")

                if info.lock_state == LockState.LOCKED:
                    print("\n✓ Lock LOCKED")
                else:
                    print("\n✗ Lock NOT LOCKED")
                    sys.exit(1)

        else:
            if json_mode:
                write_json_result(
                    command=cmd,
                    success=False,
                    error=f'Unknown command: {cmd}'
                )
            else:
                print(f"Unknown command: {cmd}")
            sys.exit(1)

    except FileNotFoundError as e:
        if json_mode:
            write_json_result(command=cmd, success=False, error=str(e))
        else:
            print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        if json_mode:
            write_json_result(command=cmd, success=False, error=str(e))
        else:
            print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
