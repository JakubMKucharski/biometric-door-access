#!/usr/bin/env python3
"""
SwitchBot Lock Ultra - AES-128-CTR encryption module
====================================================
Implementation compliant with the Lock Ultra protocol.

REVERSE ENGINEERING HISTORY:
  2026-01-30: First Wireshark analysis
  2026-01-31: Discovered the mode flag (byte 5) - solved the "drives to the mechanical stop" problem
  2026-01-31: Discovered the magnet sensor (byte 10) - signed int8
  2026-01-31: Discovered the JAMMED flag in byte 1 (bit 5)
  2026-02-02: ANALYSIS CORRECTION after mounting:
              - Byte 2 = door state (0x00=closed, 0x30=open), NOT "calibration"!
              - Byte 10 = internal mechanism position, NOT a door sensor!

Protocol:
1. Send GET_CK_IV (unencrypted) -> receive IV (16 bytes)
2. Use the IV to encrypt subsequent commands (AES-128-CTR)

Author: Module for the Yocto biometric system
"""

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from typing import Optional


class LockCrypto:
    """
    AES-128-CTR encryption for SwitchBot Lock Ultra.

    ╔═══════════════════════════════════════════════════════════════════════╗
    ║ STATUS: CONFIRMED via Wireshark + tests                               ║
    ╠═══════════════════════════════════════════════════════════════════════╣
    ║ - Algorithm: AES-128-CTR                                              ║
    ║ - Key: 16 bytes from the SwitchBot API (get_encryption_key.py)       ║
    ║ - IV: 16 bytes from the handshake response (bytes 4-19)              ║
    ║ - Output format: 57 + key_id + iv[0:2] + encrypted_payload           ║
    ╚═══════════════════════════════════════════════════════════════════════╝
    """

    # [CONFIRMED] Command to fetch the IV/nonce
    COMMAND_GET_IV = "570f2103"

    def __init__(self, key_id: str, encryption_key: str):
        """
        Args:
            key_id: Key ID (2 hex chars, e.g. "dd") - from the SwitchBot API
            encryption_key: AES-128 key (32 hex chars = 16 bytes) - from the SwitchBot API
        """
        if len(key_id) != 2:
            raise ValueError(f"key_id must be 2 hex chars")
        if len(encryption_key) != 32:
            raise ValueError(f"encryption_key must be 32 hex chars")

        self.key_id = key_id.lower()
        self.key = bytes.fromhex(encryption_key)
        self._iv: Optional[bytes] = None

    def get_iv_command(self) -> bytes:
        """
        [CONFIRMED] Returns the GET_CK_IV command to fetch the IV from the lock.

        The command is NOT encrypted - sent before the session is established.

        Output format: 57 00 00 00 0f 21 03 [key_id]
        Example:       57 00 00 00 0f 21 03 dd

        Returns:
            bytes: 8-byte command to send
        """
        key = self.COMMAND_GET_IV + self.key_id
        padded = key[:2] + "000000" + key[2:]
        return bytes.fromhex(padded)

    def set_iv(self, response: bytes) -> bool:
        """
        [CONFIRMED] Sets the IV from the lock's response.

        Handshake response format:
          Bytes 0-3:  01 00 00 00 (status OK + padding)
          Bytes 4-19: IV for encryption (16 bytes)

        Example response:
          01 00 00 00 9e ee 74 6f 4f b7 de f6 a4 e3 77 fa 50 f5 a9 fd
                      └─────────────────── IV ───────────────────────┘

        Returns:
            True on success (status == 0x01)
        """
        if len(response) < 5:
            return False

        if response[0] != 0x01:
            return False

        iv_data = bytes(response[4:])

        # Pad/trim to 16 bytes (required by AES-CTR)
        if len(iv_data) < 16:
            iv_data = iv_data + bytes(16 - len(iv_data))
        elif len(iv_data) > 16:
            iv_data = iv_data[:16]

        self._iv = iv_data
        return True

    @property
    def iv(self) -> Optional[bytes]:
        """Current IV (16 bytes) or None if not set."""
        return self._iv

    @property
    def nonce(self) -> Optional[bytes]:
        """[CONFIRMED] The nonce is the first 2 bytes of the IV - used in the packet header."""
        return self._iv[:2] if self._iv else None

    @property
    def is_ready(self) -> bool:
        """Whether the module is ready for encryption (IV set)."""
        return self._iv is not None

    def encrypt(self, command_hex: str) -> bytes:
        """
        [CONFIRMED] Encrypts a command.

        Input format (plaintext):
          57 [payload to encrypt]

        Output format (ciphertext):
          57 [key_id] [nonce 2B] [encrypted payload]

        Example:
          Input:  570f4e0101010100 (8 bytes)
          Output: 57dd9eee6ae6abf68fbc6e (11 bytes)
                  ^^ ^^───── ─────────────
                  |  |       └─ encrypted (7B)
                  |  └─ nonce (2B)
                  └─ key_id

        Args:
            command_hex: Hex command starting with "57"

        Returns:
            Encrypted packet ready to send over BLE
        """
        if not self.is_ready:
            raise RuntimeError("IV not set - call set_iv() first")

        prefix = command_hex[:2]  # "57" - not encrypted
        payload = command_hex[2:]  # rest to encrypt

        # Encrypt payload using AES-128-CTR
        cipher = Cipher(algorithms.AES(self.key), modes.CTR(self._iv))
        encryptor = cipher.encryptor()
        encrypted = encryptor.update(bytes.fromhex(payload)) + encryptor.finalize()

        # Assemble packet: prefix + key_id + nonce + encrypted
        result = prefix + self.key_id + self._iv[:2].hex() + encrypted.hex()
        return bytes.fromhex(result)

    def decrypt(self, response: bytes) -> bytes:
        """
        [CONFIRMED] Decrypts a response from the lock.

        Response format:
          Bytes 0-3:  [status 1B][key_id 1B][nonce 2B] - not encrypted
          Bytes 4+:   [encrypted data]

        Example:
          Input:  01 dd 9e ee c7 98 f9 ff 8e bd ... (20 bytes)
          Output: 01 [decrypted data]

        Returns:
            Status (1 byte) + decrypted data
        """
        if not self.is_ready:
            raise RuntimeError("IV not set")

        if len(response) < 5:
            return response

        status = response[:1]
        encrypted = response[4:]

        if len(encrypted) == 0:
            return status

        cipher = Cipher(algorithms.AES(self.key), modes.CTR(self._iv))
        decryptor = cipher.decryptor()
        decrypted = decryptor.update(encrypted) + decryptor.finalize()

        return status + decrypted


class LockCommands:
    """
    BLE commands for SwitchBot Lock Ultra.

    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                    LOCK/UNLOCK COMMAND STRUCTURE                           ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║ Plaintext format (8 bytes total, 7B payload to encrypt):                  ║
    ║                                                                           ║
    ║   57  0f  4e  01  01  XX  YY  ZZ                                         ║
    ║   ^^  ^^  ^^  ^^  ^^  ^^  ^^  ^^                                         ║
    ║   │   │   │   │   │   │   │   └── [CONFIRMED] Direction:                 ║
    ║   │   │   │   │   │   │   │         00 = LOCK                            ║
    ║   │   │   │   │   │   │   │         80 = UNLOCK (bit 7)                  ║
    ║   │   │   │   │   │   │   │                                              ║
    ║   │   │   │   │   │   │   └────── [CONFIRMED] Motion mode:               ║
    ║   │   │   │   │   │   │             01 = to calibration point (NORMAL)   ║
    ║   │   │   │   │   │   │             00 = to mechanical stop (FORCE)      ║
    ║   │   │   │   │   │   │                                                  ║
    ║   │   │   │   │   │   └────────── [HYPOTHESIS] Unknown, always 01        ║
    ║   │   │   │   │   │                                                      ║
    ║   │   │   │   │   └────────────── [HYPOTHESIS] Unknown, always 01        ║
    ║   │   │   │   │                                                          ║
    ║   │   │   │   └────────────────── [HYPOTHESIS] Device type? 01=Ultra     ║
    ║   │   │   │                                                              ║
    ║   │   │   └────────────────────── [CONFIRMED] Control command            ║
    ║   │   │                             (0x4e = 'N' = motor control?)        ║
    ║   │   │                                                                  ║
    ║   │   └────────────────────────── [CONFIRMED] Command category           ║
    ║   │                                 (0x0f = control commands)            ║
    ║   │                                                                      ║
    ║   └────────────────────────────── [CONFIRMED] Packet prefix              ║
    ║                                     (always 0x57 for commands)           ║
    ╚═══════════════════════════════════════════════════════════════════════════╝

    NOTE: Lock Ultra uses a DIFFERENT format than Lock Pro!

    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                         DISCOVERY HISTORY                                  ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║ 2026-01-30 Analysis #1:                                                    ║
    ║   - Discovered that bit 7 of the last byte sets direction (LOCK/UNLOCK)  ║
    ║   - Problem: the drive ran to the mechanical stop instead of calibration ║
    ║                                                                           ║
    ║ 2026-01-31 Analysis #2:                                                    ║
    ║   - Decrypted commands from Wireshark and compared with the code         ║
    ║   - Discovered byte YY (mode): 01=calibration, 00=force                  ║
    ║   - Discovered the payload has 7 bytes, not 6!                           ║
    ║                                                                           ║
    ║ Wireshark plaintext:  0f 4e 01 01 01 01 00 (LOCK, 7 bytes)               ║
    ║ Old code plaintext:   0f 4e 01 01 00 00    (LOCK, 6 bytes) ← WRONG!      ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """

    # =========================================================================
    # [CONFIRMED] LOCK/UNLOCK COMMANDS - NORMAL MODE (to calibration point)
    # =========================================================================
    LOCK = "570f4e0101010100"        # Mode=01 (calibrated), Direction=00 (lock)
    UNLOCK = "570f4e0101010180"      # Mode=01 (calibrated), Direction=80 (unlock)

    # =========================================================================
    # [CONFIRMED] LOCK/UNLOCK COMMANDS - FORCE MODE (to mechanical stop)
    # =========================================================================
    LOCK_FORCE = "570f4e0101010000"    # Mode=00 (force), Direction=00 (lock)
    UNLOCK_FORCE = "570f4e0101010080"  # Mode=00 (force), Direction=80 (unlock)

    # =========================================================================
    # [DEPRECATED] OLD COMMANDS - DO NOT USE
    # =========================================================================
    LOCK_LEGACY = "570f4e01010000"      # DEPRECATED - missing byte!
    UNLOCK_LEGACY = "570f4e01010080"    # DEPRECATED - missing byte!

    # =========================================================================
    # [CONFIRMED] INFO/STATUS COMMANDS
    # =========================================================================
    GET_INFO = "570f4f8107"           # Type 7 - Lock Ultra, works
    GET_INFO_5_1 = "570f4f0501"       # Type 5.1 - alternative
    GET_INFO_5_2 = "570f4f0502"       # Type 5.2 - alternative

    # =========================================================================
    # [CONFIRMED] COMMANDS THAT DO NOT WORK ON LOCK ULTRA
    # =========================================================================
    GET_INFO_ESP32 = "570f4f8101"     # Type 1 - returns 0x05 (not supported)
    LOCK_ESP32 = "570f4e01011000"     # Lock Pro format - does not work
    UNLOCK_ESP32 = "570f4e01011080"   # Lock Pro format - does not work


class LockStatus:
    """
    Status parser for SwitchBot Lock Ultra.

    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                    GET_INFO RESPONSE FORMAT                                ║
    ║                    Command: 570f4f8107 (type 7)                            ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║ Byte ║ Example  ║ Status    ║ Meaning                                     ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  0   ║ 0x01     ║CONFIRMED  ║ Response status:                            ║
    ║      ║          ║           ║   0x01 = success                            ║
    ║      ║          ║           ║   0x05 = not supported                      ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  1   ║ 0x80/88  ║CONFIRMED  ║ Flags + lock state (matches pySwitchbot):   ║
    ║      ║ /8a/a0   ║           ║                                             ║
    ║      ║          ║           ║   bit 7 (0x80): calibration (1=calibrated)  ║
    ║      ║          ║           ║   bits 6-3 (0x78): lock STATUS:             ║
    ║      ║          ║           ║     0 = LOCKED                              ║
    ║      ║          ║           ║     1 = UNLOCKED                            ║
    ║      ║          ║           ║     2 = LOCKING (in progress)               ║
    ║      ║          ║           ║     3 = UNLOCKING (in progress)             ║
    ║      ║          ║           ║     4 = LOCKING_STOP (blocked=jammed)       ║
    ║      ║          ║           ║     5 = UNLOCKING_STOP (blocked=jammed)     ║
    ║      ║          ║           ║     6 = NOT_FULLY_LOCKED (EU latch)         ║
    ║      ║          ║           ║     7 = HALF_LOCKED                         ║
    ║      ║          ║           ║   bits 2-0: unknown extra flags             ║
    ║      ║          ║           ║                                             ║
    ║      ║          ║           ║ Example byte 1 values:                      ║
    ║      ║          ║           ║   0x80 (10000000) → bits 6-3=0000 → LOCKED ║
    ║      ║          ║           ║   0x88 (10001000) → bits 6-3=0001 → UNLOCK ║
    ║      ║          ║           ║   0x8a (10001010) → bits 6-3=0001 → UNLOCK ║
    ║      ║          ║           ║   0x82 (10000010) → bits 6-3=0000 → LOCKED ║
    ║      ║          ║           ║   0xa0 (10100000) → bits 6-3=0100 → LOCK_ST║
    ║      ║          ║           ║   0xa2 (10100010) → bits 6-3=0100 → LOCK_ST║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  2   ║ 0x00/30  ║CONFIRMED  ║ Door state (external magnet sensor):        ║
    ║      ║          ║           ║   bit 4 (0x10): 1=open, 0=closed            ║
    ║      ║          ║           ║   (0x00 = closed, 0x30 = open)              ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  3   ║ 0x61     ║CONFIRMED  ║ Battery level in % (0x61 = 97%)             ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  4   ║ variable ║ UNKNOWN   ║ Unknown - NOT the lock state!               ║
    ║      ║          ║           ║ Takes 0x00 and 0x08 regardless of state.    ║
    ║      ║          ║           ║ Possibly: last operation mode or flags.     ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  5   ║ 0x01     ║HYPOTHESIS ║ Unknown (always 0x01?)                      ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  6   ║ 0x00     ║HYPOTHESIS ║ Unknown (always 0x00?)                      ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  7   ║ 0x24     ║CONFIRMED  ║ Operation counter (grows after lock/unlock) ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║ 8-9  ║ variable ║CONFIRMED  ║ Mechanism encoder position (uint16 BE):     ║
    ║      ║          ║           ║   ~56100 = unlocked position                ║
    ║      ║          ║           ║   ~55430 = locked position                  ║
    ║      ║          ║           ║   Decreases from unlocked to locked.        ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  10  ║ variable ║HYPOTHESIS ║ Unknown (variable values)                   ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║ 11-15║ variable ║HYPOTHESIS ║ Noise/timestamp (changes randomly)          ║
    ╠══════╬══════════╬═══════════╬═══════════════════════════════════════════════╣
    ║  16  ║ grows    ║CONFIRMED  ║ BLE command counter                         ║
    ╚══════╩══════════╩═══════════╩═══════════════════════════════════════════════╝

    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                         IMPORTANT NOTES                                    ║
    ╠═══════════════════════════════════════════════════════════════════════════╣
    ║ • Lock state = byte 1, bits 6-3 (mask 0x78, shift >>3).                 ║
    ║   Matches pySwitchbot (Home Assistant), confirmed by tests.              ║
    ║ • Byte 4 is NOT the lock state (bug in versions <2026-02-10).           ║
    ║ • Byte 2 = door state - bit 4 (0x10) instead of exact values.           ║
    ║ • Bytes 8-9 = mechanism encoder position (uint16 big-endian).           ║
    ║ • JAMMED = status 4 (LOCKING_STOP) or 5 (UNLOCKING_STOP).               ║
    ║ • Bytes 11-15 are noise - they change randomly.                          ║
    ║                                                                          ║
    ║ CORRECTION HISTORY:                                                      ║
    ║ • 2026-02-02: Byte 2 is the door state, not "calibration".              ║
    ║ • 2026-02-10: CRITICAL FIX - lock state from byte 1 bits 6-3            ║
    ║   instead of byte 4. Byte 4 does not correlate with the lock state.     ║
    ║   Verification: pySwitchbot + 8 samples + the SwitchBot app.            ║
    ║ • 2026-02-10: Door state - bit 4 instead of exact values.               ║
    ║ • 2026-02-10: Bytes 8-9 are the encoder position, not a "timestamp".    ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """

    # [CONFIRMED] Parsing constants
    RESPONSE_SUCCESS = 0x01
    RESPONSE_NOT_SUPPORTED = 0x05

    # [CONFIRMED 2026-02-10] Byte 1 - bit structure
    # Bit 7:     calibration (1 = calibrated)
    # Bits 6-3:  lock status (enum 0-7)
    # Bits 2-0:  unknown flags
    LOCK_STATUS_MASK = 0x78     # bits 6-3
    LOCK_STATUS_SHIFT = 3
    CALIBRATION_BIT = 0x80      # bit 7

    # [CONFIRMED 2026-02-10] Lock status values (bits 6-3 of byte 1)
    # Matches the pySwitchbot LockStatus enum
    STATUS_LOCKED = 0           # locked
    STATUS_UNLOCKED = 1         # unlocked
    STATUS_LOCKING = 2          # locking in progress (motor running)
    STATUS_UNLOCKING = 3        # unlocking in progress (motor running)
    STATUS_LOCKING_STOP = 4     # blocked while locking (JAMMED)
    STATUS_UNLOCKING_STOP = 5   # blocked while unlocking (JAMMED)
    STATUS_NOT_FULLY_LOCKED = 6 # not fully locked (EU latch)
    STATUS_HALF_LOCKED = 7      # partially locked (Lock2 EU)

    # Mapping of status to lock_state string
    _STATUS_MAP = {
        0: 'locked',
        1: 'unlocked',
        2: 'locking',
        3: 'unlocking',
        4: 'locking_stop',
        5: 'unlocking_stop',
        6: 'not_fully_locked',
        7: 'half_locked',
    }

    # Statuses meaning mechanical blockage (jammed)
    _JAMMED_STATUSES = {4, 5}  # LOCKING_STOP, UNLOCKING_STOP

    # [CONFIRMED 2026-02-10] Byte 2 - door state
    DOOR_OPEN_BIT = 0x10    # bit 4 = door open

    @staticmethod
    def parse(data: bytes) -> dict:
        """
        Parses a decrypted GET_INFO response (type 7).

        Matches pySwitchbot (Home Assistant) - lock state from byte 1, bits 6-3.

        Returns:
            Dict with fields:
                - success (bool): Whether the command succeeded
                - lock_state (str): 'locked', 'unlocked', 'locking', 'unlocking',
                                    'locking_stop', 'unlocking_stop',
                                    'not_fully_locked', 'half_locked', 'unknown'
                - door_state (str): 'closed', 'open', 'unknown'
                - jammed (bool): True for locking_stop / unlocking_stop
                - calibration (bool): Whether the lock is calibrated
                - battery (int|None): Battery level in %
                - encoder_position (int|None): Mechanism encoder position (uint16)
                - operation_count (int|None): Lock operation counter
                - command_count (int|None): BLE command counter
                - raw (str): Raw data in hex
        """
        result = {
            'success': False,
            'lock_state': 'unknown',
            'door_state': 'unknown',
            'jammed': False,
            'calibration': False,
            'battery': None,
            'encoder_position': None,
            'operation_count': None,
            'command_count': None,
            'raw': data.hex() if data else ''
        }

        if not data or len(data) < 1:
            return result

        # [CONFIRMED] Byte 0: Response status
        result['success'] = (data[0] == LockStatus.RESPONSE_SUCCESS)

        if not result['success']:
            return result

        # [CONFIRMED 2026-02-10] Byte 1: Calibration + lock status + flags
        if len(data) >= 2:
            byte1 = data[1]

            # Bit 7: calibration
            result['calibration'] = bool(byte1 & LockStatus.CALIBRATION_BIT)

            # Bits 6-3: lock status (enum 0-7)
            status_code = (byte1 & LockStatus.LOCK_STATUS_MASK) >> LockStatus.LOCK_STATUS_SHIFT
            result['lock_state'] = LockStatus._STATUS_MAP.get(status_code, 'unknown')

            # Jammed = blocked statuses (4=LOCKING_STOP, 5=UNLOCKING_STOP)
            result['jammed'] = status_code in LockStatus._JAMMED_STATUSES

        # [CONFIRMED 2026-02-10] Byte 2: Door state (bit 4)
        if len(data) >= 3:
            result['door_state'] = 'open' if (data[2] & LockStatus.DOOR_OPEN_BIT) else 'closed'

        # [CONFIRMED] Byte 3: Battery level (%)
        if len(data) >= 4:
            result['battery'] = data[3]

        # [CONFIRMED] Byte 7: Lock operation counter
        if len(data) >= 8:
            result['operation_count'] = data[7]

        # [CONFIRMED 2026-02-10] Bytes 8-9: Mechanism encoder position (uint16 BE)
        if len(data) >= 10:
            result['encoder_position'] = (data[8] << 8) | data[9]

        # [CONFIRMED] Byte 16: BLE command counter
        if len(data) >= 17:
            result['command_count'] = data[16]

        return result


class StatusBroadcast:
    """
    Parser for status packets broadcast by the lock (0x0f).
    Broadcast every ~300ms during an active session.
    """

    PACKET_TYPE = 0x0f

    @staticmethod
    def is_status_packet(data: bytes) -> bool:
        """Checks whether a packet is a status broadcast."""
        return len(data) > 0 and data[0] == StatusBroadcast.PACKET_TYPE


# =============================================================================
# Test and verification
# =============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("SwitchBot Lock Ultra - Encryption module test")
    print("=" * 70)

    # Dummy test credentials - real values come from config_switchbot.yaml
    # (key_id + encryption_key are obtained from the SwitchBot API)
    KEY_ID = "dd"
    ENCRYPTION_KEY = "00112233445566778899aabbccddeeff"

    crypto = LockCrypto(KEY_ID, ENCRYPTION_KEY)

    # TEST 1: GET_IV
    print("\n[TEST 1] GET_IV command")
    iv_cmd = crypto.get_iv_command()
    print(f"  Generated: {iv_cmd.hex()}")
    assert iv_cmd.hex() == "570000000f2103dd"
    print("  ✓ OK")

    # TEST 2: IV
    print("\n[TEST 2] Setting the IV")
    handshake = bytes.fromhex("010000009eee746f4fb7def6a4e377fa50f5a9fd")
    assert crypto.set_iv(handshake)
    print(f"  Nonce: {crypto.nonce.hex()}")
    print("  ✓ OK")

    # TEST 3: UNLOCKED, door closed (byte 1 = 0x88 → bits 6-3 = 0001)
    print("\n[TEST 3] UNLOCKED, door closed")
    raw = bytes.fromhex("0188005008010026fd00db240000003525")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"calibration={p['calibration']}, encoder={p['encoder_position']}")
    assert p['lock_state'] == 'unlocked'
    assert p['door_state'] == 'closed'
    assert p['jammed'] == False
    assert p['calibration'] == True
    print("  ✓ OK")

    # TEST 4: UNLOCKED, door closed (byte 1 = 0x88, different encoder position)
    print("\n[TEST 4] UNLOCKED, door closed (different position)")
    raw = bytes.fromhex("01880050000100adfe00da16d890db2a27")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"encoder={p['encoder_position']}")
    assert p['lock_state'] == 'unlocked'
    assert p['door_state'] == 'closed'
    assert p['jammed'] == False
    print("  ✓ OK")

    # TEST 5: UNLOCKED, door closed (byte 1 = 0x88, mechanism closer to locked)
    print("\n[TEST 5] UNLOCKED, door closed (mechanism closer to the locked position)")
    raw = bytes.fromhex("018800500801003ad994084cf6d2e45f28")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"encoder={p['encoder_position']}")
    assert p['lock_state'] == 'unlocked'
    assert p['door_state'] == 'closed'
    assert p['jammed'] == False
    print("  ✓ OK")

    # TEST 6: LOCKED, door closed (byte 1 = 0x80 → bits 6-3 = 0000)
    print("\n[TEST 6] LOCKED, door closed")
    raw = bytes.fromhex("018000500001000cd8880842f6d9e4572a")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"encoder={p['encoder_position']}")
    assert p['lock_state'] == 'locked'
    assert p['door_state'] == 'closed'
    assert p['jammed'] == False
    print("  ✓ OK")

    # TEST 7: UNLOCKED, door OPEN (byte 2 = 0x30 → bit 4 = 1)
    print("\n[TEST 7] UNLOCKED, door OPEN")
    raw = bytes.fromhex("0188305008010024db28020bfecf00822e")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"encoder={p['encoder_position']}")
    assert p['lock_state'] == 'unlocked'
    assert p['door_state'] == 'open'
    assert p['jammed'] == False
    print("  ✓ OK")

    # TEST 8: JAMMED (byte 1 = 0xa2 → bits 6-3 = 0100 = LOCKING_STOP)
    print("\n[TEST 8] JAMMED (LOCKING_STOP)")
    raw = bytes.fromhex("01a23052080100a9f802d8b6ffffd8b235")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, jammed={p['jammed']}, "
          f"calibration={p['calibration']}")
    assert p['jammed'] == True
    assert p['lock_state'] == 'locking_stop'
    assert p['door_state'] == 'open'  # door sensor independent from jammed
    assert p['calibration'] == True
    print("  ✓ OK")

    # TEST 9: Verification with data from the 2026-02-10 debug session
    # Sample 0: BLE unlock, byte 1 = 0x8a (UNLOCKED), byte 4 = 0x00 (old bug!)
    print("\n[TEST 9] Verification with debug data (BLE unlock)")
    raw = bytes.fromhex("018a006100010024db2807ccf766e4bd15")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, battery={p['battery']}%, "
          f"encoder={p['encoder_position']}")
    assert p['lock_state'] == 'unlocked'  # byte 1 bits 6-3 = 0001
    assert p['door_state'] == 'closed'
    assert p['battery'] == 97  # 0x61
    print("  ✓ OK (the old parser would have said 'locked' from byte 4!)")

    # TEST 10: Sample 7 from the session: auto-lock (byte 1 = 0x80 → LOCKED)
    print("\n[TEST 10] Auto-lock (LOCKED)")
    raw = bytes.fromhex("018000610001002adb3e08f5faa6fe3c19")
    p = LockStatus.parse(raw)
    print(f"  lock={p['lock_state']}, door={p['door_state']}, battery={p['battery']}%")
    assert p['lock_state'] == 'locked'
    assert p['door_state'] == 'closed'
    print("  ✓ OK")

    print("\n" + "=" * 70)
    print("All tests OK!")
    print("=" * 70)
