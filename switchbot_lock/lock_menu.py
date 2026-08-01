#!/usr/bin/env python3
"""
SwitchBot Lock Ultra - Interactive menu
========================================
Interactive interface for controlling the lock.
Run without arguments for menu mode.

Author: Module for the Yocto biometric system
"""

import sys
import time
import os

# Add the package directory to the path (for standalone runs)
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

# Terminal colors
class Colors:
    RESET = '\033[0m'
    BOLD = '\033[1m'
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'


def print_header():
    """Prints the header."""
    print()
    print(f"{Colors.CYAN}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD} SwitchBot Lock Ultra - Control panel{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*60}{Colors.RESET}")


def print_menu():
    """Prints the menu."""
    print()
    print(f" {Colors.BOLD}MENU:{Colors.RESET}")
    print()
    print(f"   {Colors.GREEN}1{Colors.RESET} - Lock status (GET_INFO)")
    print(f"   {Colors.GREEN}2{Colors.RESET} - {Colors.YELLOW}UNLOCK{Colors.RESET} the lock")
    print(f"   {Colors.GREEN}3{Colors.RESET} - {Colors.RED}LOCK{Colors.RESET} the lock")
    print(f"   {Colors.GREEN}4{Colors.RESET} - Test all INFO commands")
    print(f"   {Colors.GREEN}5{Colors.RESET} - Check the battery")
    print()
    print(f"   {Colors.BLUE}0{Colors.RESET} - Exit")
    print()


def get_status():
    """Fetches and prints the lock status."""
    from lock_controller import LockController

    print(f"\n{Colors.CYAN}[STATUS] Connecting to the lock...{Colors.RESET}")

    lock = LockController()
    info = lock.get_status()

    print()
    print(f"{'='*50}")
    print(f" LOCK STATUS")
    print(f"{'='*50}")

    if info.success:
        # Lock state with JAMMED handling
        if info.jammed:
            lock_color = Colors.RED
            lock_str = "JAMMED (BLOCKED!)"
        elif info.lock_state.value == 'locked':
            lock_color = Colors.GREEN
            lock_str = "LOCKED"
        elif info.lock_state.value == 'unlocked':
            lock_color = Colors.YELLOW
            lock_str = "UNLOCKED"
        else:
            lock_color = Colors.YELLOW
            lock_str = info.lock_state.value.upper()
        print(f"  Lock:              {lock_color}{lock_str}{Colors.RESET}")

        # Door state
        if info.door_state.value == 'open':
            door_color = Colors.RED
        elif info.door_state.value == 'closed':
            door_color = Colors.GREEN
        else:
            door_color = Colors.YELLOW

        # Add the encoder position if available
        if info.encoder_position is not None:
            signal_str = f" (encoder: {info.encoder_position})"
        else:
            signal_str = ""
        print(f"  Door:              {door_color}{info.door_state.value.upper()}{signal_str}{Colors.RESET}")

        # Battery
        if info.battery is not None:
            bat_color = Colors.GREEN if info.battery > 20 else Colors.RED
            print(f"  Battery:           {bat_color}{info.battery}%{Colors.RESET}")

        # Additional info

        if info.operation_count is not None:
            print(f"  Operation counter: {info.operation_count}")
        if info.command_count is not None:
            print(f"  Command counter:   {info.command_count}")
    else:
        print(f"  {Colors.RED}ERROR: {info.error or 'Cannot read status'}{Colors.RESET}")

    print(f"  Raw:               {info.raw}")
    print(f"{'='*50}")


def do_unlock():
    """Unlocks the lock."""
    from lock_controller import LockController

    print(f"\n{Colors.YELLOW}!!! WARNING: The lock will be UNLOCKED !!!{Colors.RESET}")

    try:
        confirm = input("Continue? (yes/no): ").strip().lower()
        if confirm != 'yes':
            print("Cancelled.")
            return
    except EOFError:
        print("Cancelled.")
        return

    print(f"\n{Colors.CYAN}[UNLOCK] Unlocking...{Colors.RESET}")

    lock = LockController()

    if lock.unlock():
        print(f"\n{Colors.GREEN}{'='*50}")
        print(f" ✓ LOCK UNLOCKED!")
        print(f"{'='*50}{Colors.RESET}")
    else:
        print(f"\n{Colors.RED}✗ Unlocking error{Colors.RESET}")


def do_lock():
    """Locks the lock."""
    from lock_controller import LockController

    print(f"\n{Colors.RED}!!! WARNING: The lock will be LOCKED !!!{Colors.RESET}")

    try:
        confirm = input("Continue? (yes/no): ").strip().lower()
        if confirm != 'yes':
            print("Cancelled.")
            return
    except EOFError:
        print("Cancelled.")
        return

    print(f"\n{Colors.CYAN}[LOCK] Locking...{Colors.RESET}")

    lock = LockController()

    if lock.lock():
        print(f"\n{Colors.GREEN}{'='*50}")
        print(f" ✓ LOCK LOCKED!")
        print(f"{'='*50}{Colors.RESET}")
    else:
        print(f"\n{Colors.RED}✗ Locking error{Colors.RESET}")


def test_all_info():
    """Tests all INFO commands."""
    from lock_crypto import LockCrypto, LockCommands
    from lock_ble import LockBLE
    import yaml

    print(f"\n{Colors.CYAN}[TEST] Testing INFO commands...{Colors.RESET}")

    # Load config
    with open('config_switchbot.yaml', 'r') as f:
        config = yaml.safe_load(f)

    ble = LockBLE(config['ble']['adapter_path'])
    crypto = LockCrypto(config['encryption']['key_id'],
                        config['encryption']['encryption_key'])
    mac = config['device']['mac_address']

    info_commands = [
        ("GET_INFO (type 7)", LockCommands.GET_INFO),
        ("GET_INFO_5_1", LockCommands.GET_INFO_5_1),
        ("GET_INFO_5_2", LockCommands.GET_INFO_5_2),
    ]

    try:
        # Connect
        print("  Connecting...")
        if not ble.scan(mac, 10) or not ble.connect(mac, 15):
            print(f"  {Colors.RED}Connection error{Colors.RESET}")
            return

        ble.enable_notify(lambda d: None)

        # Fetch the IV
        print("  Fetching IV...")
        ble.write(crypto.get_iv_command())
        response = ble.wait_response(5.0)

        if not response or not crypto.set_iv(response):
            print(f"  {Colors.RED}IV error{Colors.RESET}")
            ble.disconnect()
            return

        print(f"  IV: {crypto.iv.hex()}")

        # Test the commands
        print()
        print(f"{'='*60}")

        for name, cmd in info_commands:
            print(f"\n  {Colors.BOLD}{name}{Colors.RESET}")
            print(f"    Raw:         {cmd}")

            encrypted = crypto.encrypt(cmd)
            print(f"    Encrypted:   {encrypted.hex()}")

            ble.write(encrypted)
            response = ble.wait_response(3.0)

            if response:
                decrypted = crypto.decrypt(response)
                print(f"    Response:    {response.hex()}")
                print(f"    Decrypted:   {decrypted.hex()}")
            else:
                print(f"    {Colors.RED}No response{Colors.RESET}")

            time.sleep(0.3)

        print(f"\n{'='*60}")

        # Disconnect
        ble.disable_notify()
        ble.disconnect()
        print("\n  Disconnected.")

    except Exception as e:
        print(f"  {Colors.RED}Error: {e}{Colors.RESET}")
        try:
            ble.disconnect()
        except:
            pass


def check_battery():
    """Checks the battery."""
    from lock_controller import LockController

    print(f"\n{Colors.CYAN}[BATTERY] Checking the battery...{Colors.RESET}")

    lock = LockController()
    battery = lock.get_battery()

    if battery is not None:
        color = Colors.GREEN if battery > 20 else Colors.RED
        print(f"\n  Battery: {color}{battery}%{Colors.RESET}")
    else:
        print(f"\n  {Colors.RED}Cannot read the battery{Colors.RESET}")


def interactive_menu():
    """Main interactive menu loop."""
    print_header()

    while True:
        print_menu()

        try:
            choice = input(f" Select an option [{Colors.GREEN}0-5{Colors.RESET}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if choice == '0':
            print("\nGoodbye!")
            break
        elif choice == '1':
            get_status()
        elif choice == '2':
            do_unlock()
        elif choice == '3':
            do_lock()
        elif choice == '4':
            test_all_info()
        elif choice == '5':
            check_battery()
        else:
            print(f"\n{Colors.RED}Invalid option: {choice}{Colors.RESET}")

        print()
        try:
            input("Press ENTER to continue...")
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break


def run_single_command(cmd: str, args: list):
    """Executes a single command (non-interactive mode)."""
    from lock_controller import LockController

    lock = LockController()

    if cmd == 'status':
        info = lock.get_status()
        print(f"SUCCESS={info.success}")
        print(f"LOCK_STATE={info.lock_state.value}")
        print(f"DOOR_STATE={info.door_state.value}")
        print(f"JAMMED={info.jammed}")
        print(f"CALIBRATION={info.calibration}")
        print(f"BATTERY={info.battery}")
        print(f"ENCODER_POSITION={info.encoder_position}")
        print(f"OPERATION_COUNT={info.operation_count}")
        print(f"COMMAND_COUNT={info.command_count}")
        print(f"RAW={info.raw}")
        if info.error:
            print(f"ERROR={info.error}")
        sys.exit(0 if info.success else 1)

    elif cmd == 'lock':
        force = '--force' in args
        result = lock.lock(force=force)
        print(f"RESULT={'OK' if result else 'FAIL'}")
        if force:
            print("MODE=force (to the mechanical stop)")
        else:
            print("MODE=calibrated (to the calibration point)")
        sys.exit(0 if result else 1)

    elif cmd == 'unlock':
        force = '--force' in args
        result = lock.unlock(force=force)
        print(f"RESULT={'OK' if result else 'FAIL'}")
        if force:
            print("MODE=force (to the mechanical stop)")
        else:
            print("MODE=calibrated (to the calibration point)")
        sys.exit(0 if result else 1)

    elif cmd == 'battery':
        battery = lock.get_battery()
        if battery is not None:
            print(f"BATTERY={battery}")
            sys.exit(0)
        else:
            print("BATTERY=ERROR")
            sys.exit(1)

    elif cmd == 'is_locked':
        result = lock.is_locked()
        if result is True:
            print("LOCKED=true")
            sys.exit(0)
        elif result is False:
            print("LOCKED=false")
            sys.exit(0)
        else:
            print("LOCKED=unknown")
            sys.exit(1)

    elif cmd == 'is_door_open':
        result = lock.is_door_open()
        if result is True:
            print("DOOR_OPEN=true")
            sys.exit(0)
        elif result is False:
            print("DOOR_OPEN=false")
            sys.exit(0)
        else:
            print("DOOR_OPEN=unknown")
            sys.exit(1)

    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


def main():
    """Main function."""
    args = sys.argv[1:]

    # No arguments = interactive mode
    if not args:
        interactive_menu()
        return

    cmd = args[0].lower()

    # Help
    if cmd in ['-h', '--help', 'help']:
        print("""
SwitchBot Lock Ultra - Control panel

USAGE:
    python3 lock_menu.py              # Interactive mode (menu)
    python3 lock_menu.py <command>    # Single command mode

COMMANDS:
    status       Fetch lock status
    lock         Lock the lock (defaults to the calibration point)
    unlock       Unlock the lock (defaults to the calibration point)
    battery      Check the battery
    is_locked    Is the lock locked? (true/false/unknown)
    is_door_open Is the door open? (true/false/unknown)

OPTIONS:
    --force      Drive to the mechanical stop instead of the calibration point
                 WARNING: Use with caution! May cause increased wear.

EXAMPLES:
    python3 lock_menu.py status
    python3 lock_menu.py lock
    python3 lock_menu.py unlock
    python3 lock_menu.py lock --force    # To the stop (not recommended)
    python3 lock_menu.py unlock --force  # To the stop (not recommended)

MOTION MODES (discovered 2026-01-31):
    Default (without --force): The drive stops at the calibrated point
    Force (with --force):      The drive runs to the mechanical stop
""")
        return

    # Single command mode
    run_single_command(cmd, args)


if __name__ == "__main__":
    main()
