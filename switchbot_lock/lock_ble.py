#!/usr/bin/env python3
"""
SwitchBot Lock Ultra - BLE communication via BlueZ D-Bus
========================================================
Native BLE communication without bleak/bluepy - dbus-python only.

Author: Module for the Yocto biometric system
"""

import dbus
import dbus.mainloop.glib
import time
import threading
from typing import Optional, Callable
from gi.repository import GLib


# BlueZ D-Bus constants
BLUEZ = "org.bluez"
ADAPTER_IF = "org.bluez.Adapter1"
DEVICE_IF = "org.bluez.Device1"
CHAR_IF = "org.bluez.GattCharacteristic1"
PROPS_IF = "org.freedesktop.DBus.Properties"
OM_IF = "org.freedesktop.DBus.ObjectManager"


class BLEError(Exception):
    """BLE communication error."""
    pass


class LockBLE:
    """
    BLE communication with SwitchBot Lock via BlueZ D-Bus.

    Thread-safe: wait_response() uses threading.Event instead of GLib.MainLoop.

    Mechanism:
    - D-Bus signals (PropertiesChanged) are dispatched by the GLib main loop
      in the process's main thread (the same one as GStreamer).
    - _on_notify is called in the main thread → stores data + sets the Event.
    - wait_response (called from the BLE daemon thread) does event.wait(timeout).
    - ZERO GLib.MainLoop in daemon threads = no conflict with the GStreamer pipeline.
    """

    # SwitchBot characteristic UUIDs
    TX_UUID = "cba20002-224d-11e6-9fb8-0002a5d5c51b"
    RX_UUID = "cba20003-224d-11e6-9fb8-0002a5d5c51b"

    def __init__(self, adapter_path: str = "/org/bluez/hci0"):
        """
        Args:
            adapter_path: D-Bus path to the BT adapter
        """
        dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)

        self.bus = dbus.SystemBus()
        self.adapter_path = adapter_path
        self.device_path: Optional[str] = None
        self._tx_path: Optional[str] = None
        self._rx_path: Optional[str] = None
        self._callback: Optional[Callable] = None
        self._connected = False

        # Thread-safe response synchronization:
        # _on_notify (GLib main thread) → _response_data + _response_event.set()
        # wait_response (daemon thread) → _response_event.wait(timeout)
        self._response_event = threading.Event()
        self._response_data: Optional[bytes] = None
        self._response_lock = threading.Lock()

        self._init_adapter()

    def _init_adapter(self):
        """Checks and powers on the BT adapter."""
        try:
            adapter = self.bus.get_object(BLUEZ, self.adapter_path)
            props = dbus.Interface(adapter, PROPS_IF)

            if not props.Get(ADAPTER_IF, "Powered"):
                props.Set(ADAPTER_IF, "Powered", dbus.Boolean(True))
                time.sleep(1)
        except dbus.DBusException as e:
            raise BLEError(f"Adapter unavailable: {e}")

    def _mac_to_path(self, mac: str) -> str:
        """Converts a MAC address to a D-Bus path."""
        return f"{self.adapter_path}/dev_{mac.upper().replace(':', '_')}"

    def scan(self, mac: str, timeout: int = 10) -> bool:
        """
        Scans for the device.

        Returns:
            True if found
        """
        device_path = self._mac_to_path(mac)

        # Check if already known
        try:
            device = self.bus.get_object(BLUEZ, device_path)
            props = dbus.Interface(device, PROPS_IF)
            props.Get(DEVICE_IF, "Address")
            self.device_path = device_path
            return True
        except dbus.DBusException:
            pass

        # Scan
        adapter = self.bus.get_object(BLUEZ, self.adapter_path)
        adapter_if = dbus.Interface(adapter, ADAPTER_IF)

        try:
            adapter_if.SetDiscoveryFilter({
                "Transport": dbus.String("le"),
                "DuplicateData": dbus.Boolean(False)
            })
            adapter_if.StartDiscovery()

            start = time.time()
            while time.time() - start < timeout:
                try:
                    device = self.bus.get_object(BLUEZ, device_path)
                    props = dbus.Interface(device, PROPS_IF)
                    props.Get(DEVICE_IF, "Address")
                    self.device_path = device_path
                    adapter_if.StopDiscovery()
                    return True
                except dbus.DBusException:
                    time.sleep(0.5)

            adapter_if.StopDiscovery()
            return False

        except dbus.DBusException as e:
            try:
                adapter_if.StopDiscovery()
            except:
                pass
            raise BLEError(f"Scan error: {e}")

    def connect(self, mac: str, timeout: int = 15) -> bool:
        """
        Connects to the device.

        Returns:
            True if connected
        """
        if not self.device_path:
            self.device_path = self._mac_to_path(mac)

        try:
            device = self.bus.get_object(BLUEZ, self.device_path)
            device_if = dbus.Interface(device, DEVICE_IF)
            props = dbus.Interface(device, PROPS_IF)

            # Already connected?
            if props.Get(DEVICE_IF, "Connected"):
                self._connected = True
                self._find_characteristics()
                return True

            # Connect
            device_if.Connect()

            start = time.time()
            while time.time() - start < timeout:
                try:
                    connected = props.Get(DEVICE_IF, "Connected")
                    resolved = props.Get(DEVICE_IF, "ServicesResolved")

                    if connected and resolved:
                        self._connected = True
                        self._find_characteristics()
                        return True
                except dbus.DBusException:
                    pass
                time.sleep(0.5)

            return False

        except dbus.DBusException as e:
            raise BLEError(f"Connection error: {e}")

    def disconnect(self):
        """Disconnects from the device."""
        if not self.device_path:
            return

        try:
            device = self.bus.get_object(BLUEZ, self.device_path)
            dbus.Interface(device, DEVICE_IF).Disconnect()
        except:
            pass

        self._connected = False
        self._tx_path = None
        self._rx_path = None

    def _find_characteristics(self):
        """Finds GATT characteristics."""
        if not self.device_path:
            return

        try:
            manager = self.bus.get_object(BLUEZ, "/")
            objects = dbus.Interface(manager, OM_IF).GetManagedObjects()

            for path, interfaces in objects.items():
                if not path.startswith(self.device_path):
                    continue

                if CHAR_IF in interfaces:
                    uuid = str(interfaces[CHAR_IF].get("UUID", "")).lower()

                    if uuid == self.TX_UUID.lower():
                        self._tx_path = path
                    elif uuid == self.RX_UUID.lower():
                        self._rx_path = path
        except:
            pass

    def write(self, data: bytes) -> bool:
        """
        Sends data to the lock (TX characteristic).

        Returns:
            True on success
        """
        if not self._tx_path:
            return False

        try:
            char = self.bus.get_object(BLUEZ, self._tx_path)
            char_if = dbus.Interface(char, CHAR_IF)

            dbus_data = dbus.Array([dbus.Byte(b) for b in data], signature='y')
            char_if.WriteValue(dbus_data, {"type": "request"})
            return True
        except dbus.DBusException:
            return False

    def enable_notify(self, callback: Callable[[bytes], None]) -> bool:
        """
        Enables notifications from the RX characteristic.

        Args:
            callback: Function(data: bytes) called on response
        """
        if not self._rx_path:
            return False

        self._callback = callback

        try:
            char = self.bus.get_object(BLUEZ, self._rx_path)

            self.bus.add_signal_receiver(
                self._on_notify,
                signal_name="PropertiesChanged",
                dbus_interface=PROPS_IF,
                path=self._rx_path
            )

            dbus.Interface(char, CHAR_IF).StartNotify()
            return True
        except dbus.DBusException:
            return False

    def _on_notify(self, interface: str, changed: dict, invalidated: list):
        """
        BLE notification handler.

        NOTE: Called in the GLib main thread context (GStreamer dispatch).
        Thread-safe: stores data + sets the Event for wait_response().
        """
        if interface != CHAR_IF:
            return

        if "Value" in changed:
            data = bytes(changed["Value"])

            # Call the user callback (in the main thread)
            if self._callback:
                self._callback(data)

            # Set response for wait_response() (thread-safe)
            with self._response_lock:
                self._response_data = data
            self._response_event.set()

    def disable_notify(self):
        """Disables notifications."""
        if not self._rx_path:
            return

        try:
            char = self.bus.get_object(BLUEZ, self._rx_path)
            dbus.Interface(char, CHAR_IF).StopNotify()
        except:
            pass

    def wait_response(self, timeout: float = 5.0) -> Optional[bytes]:
        """
        Waits for a response (notification) - thread-safe.

        Two operating modes:

        1. With GStreamer (daemons in step5.py):
           GStreamer main loop dispatches D-Bus signals → _on_notify in main thread
           → sets the Event → here event.wait() unblocks.
           context.acquire() returns False (GStreamer holds the context) → skip pump.

        2. Standalone (lock_controller.py CLI):
           No external main loop → context.acquire() succeeds →
           manual GLib context pump dispatches D-Bus signals → _on_notify → Event.

        Returns:
            Received data or None on timeout
        """
        # Clear state before waiting
        with self._response_lock:
            self._response_data = None
        self._response_event.clear()

        context = GLib.MainContext.default()
        deadline = time.time() + timeout

        while not self._response_event.is_set() and time.time() < deadline:
            # Try to acquire the GLib context and dispatch pending signals
            # If GStreamer holds the context → acquire() returns False → skip
            # If standalone → acquire() succeeds → dispatch D-Bus signals
            if context.acquire():
                try:
                    while context.pending():
                        context.iteration(False)
                finally:
                    context.release()

            # Wait for the Event (50ms) - responsiveness vs CPU balance
            self._response_event.wait(timeout=0.05)

        # Fetch the data
        with self._response_lock:
            data = self._response_data
            self._response_data = None

        return data

    @property
    def is_connected(self) -> bool:
        return self._connected


# =============================================================================
# Test
# =============================================================================
if __name__ == "__main__":
    print("LockBLE module test")
    print("=" * 50)

    # Set your lock's MAC address here (see config_switchbot.yaml)
    MAC = "XX:XX:XX:XX:XX:XX"

    ble = LockBLE()

    print(f"Scanning for {MAC}...")
    if ble.scan(MAC, timeout=10):
        print("  Found!")

        print("Connecting...")
        if ble.connect(MAC, timeout=15):
            print("  Connected!")
            print(f"  TX: {ble._tx_path}")
            print(f"  RX: {ble._rx_path}")

            ble.disconnect()
            print("  Disconnected")
        else:
            print("  Connection error")
    else:
        print("  Not found")
