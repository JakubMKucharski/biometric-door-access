# SwitchBot Lock Ultra — BLE protocol (reverse engineering)

> **Last update:** 2026-02-10  
> **Sources:** pySwitchbot v1.0.0 (Home Assistant), Wireshark, live tests  
> **Official documentation:** NONE — OpenWonderLabs has not published a BLE API for locks  
> (Issue #5 in SwitchBotAPI-BLE since 06/2022, 19 upvotes, no response)

---

## 1. BLE communication

| Parameter | Value |
|---|---|
| Device type | `o` (0x6F) — Smart Lock |
| Company ID | `0x0969` |
| Service UUID | `0xfd3d` |
| MTU | 20 bytes |
| Encryption | AES-128-CTR (key from the SwitchBot cloud) |

### BLE session

1. Scan → Connect → Enable notifications
2. **IV Handshake**: send `570000000f2103{KEY_ID}` → response with a 4-byte IV
3. From this moment all commands are AES-128-CTR encrypted (nonce = IV + counter)
4. Command → response (timeout ~5s)

---

## 2. GET_INFO response (command `570f4f8107`)

### Byte map

```
Byte  Examples        Status       Description
────────────────────────────────────────────────────────────────────
 0    0x01             CONFIRMED    Response status:
                                      0x01 = success
                                      0x05 = not supported

 1    0x80/88/8a/a2    CONFIRMED    Flags + lock status (THE KEY!):
                                      bit 7 (0x80) = calibration
                                      bits 6-3 (0x78) = LOCK STATUS
                                      bits 2-0 = unknown flags

 2    0x00/0x30        CONFIRMED    Door state (magnetic sensor):
                                      bit 4 (0x10): 1=open, 0=closed

 3    0x61 (=97%)      CONFIRMED    Battery level (%)

 4    0x00/0x08        UNKNOWN      NOT the lock state!
                                      Changes independently of position.
                                      Possibly: last operation mode.

 5    0x01             HYPOTHESIS   Unknown (constant?)
 6    0x00             HYPOTHESIS   Unknown (constant?)

 7    increasing       CONFIRMED    Operation counter (lock/unlock)

 8-9  uint16 BE        CONFIRMED    Mechanism encoder position:
                                      ~56100 = unlocked
                                      ~55430 = locked
                                      Decreases from unlocked → locked

 10   variable         HYPOTHESIS   Unknown (variable values)
 11-15 variable        HYPOTHESIS   Noise/timestamp (random)

 16   increasing       CONFIRMED    BLE command counter
```

### Lock status — byte 1, bits 6-3

**Parsing:** `(byte1 & 0x78) >> 3`  
**Consistent with:** pySwitchbot `_parse_lock_data()` — the only confirmed implementation

| Value | Name (pySwitchbot) | Description | String in code |
|---|---|---|---|
| 0 | LOCKED | Locked | `'locked'` |
| 1 | UNLOCKED | Unlocked | `'unlocked'` |
| 2 | LOCKING | Locking in progress | `'locking'` |
| 3 | UNLOCKING | Unlocking in progress | `'unlocking'` |
| 4 | LOCKING_STOP | Blocked while locking (JAMMED) | `'locking_stop'` |
| 5 | UNLOCKING_STOP | Blocked while unlocking (JAMMED) | `'unlocking_stop'` |
| 6 | NOT_FULLY_LOCKED | Not fully locked (EU latch) | `'not_fully_locked'` |
| 7 | HALF_LOCKED | Partially locked (Lock2 EU) | `'half_locked'` |

### Verification with test data

| Byte 1 | Binary | Bits 6-3 | Status | Byte 4 | Old parser |
|---|---|---|---|---|---|
| `0x8a` | `10001010` | `0001` = 1 | UNLOCKED ✓ | `0x00` | ~~LOCKED~~ ✗ |
| `0x88` | `10001000` | `0001` = 1 | UNLOCKED ✓ | `0x08` | UNLOCKED ✓ |
| `0x80` | `10000000` | `0000` = 0 | LOCKED ✓ | `0x00` | LOCKED ✓ |
| `0x82` | `10000010` | `0000` = 0 | LOCKED ✓ | `0x08` | ~~UNLOCKED~~ ✗ |
| `0xa2` | `10100010` | `0100` = 4 | LOCKING_STOP ✓ | — | — |

> **BUG fixed 2026-02-10:** The old parser read byte 4 as the lock state.
> Byte 4 takes values 0x00 and 0x08 **independently** of the actual lock position.
> This caused the "Already locked" bug in the auto-lock daemon when the lock was physically open.

### Door state — byte 2, bit 4

**Parsing:** `bool(byte2 & 0x10)`  
**Consistent with:** pySwitchbot `bool(data[1] & 0b00010000)` (data[1] = our byte 2)

Checking bit 4 is more robust than comparing exact values (0x00/0x30),
because other bits may change.

---

## 3. Commands

### General format

After encryption, commands are sent as a write to the BLE characteristic.
Prefixes: `570f4e01` = lock control, `570f4f81` = information queries.

### Control commands (type `0x4e`)

```
Command               Hex                     Byte 5  Byte 6  Byte 8
─────────────────────────────────────────────────────────────────────
LOCK (calibration)    570f4e01 01 01 01 00    01      01      00
UNLOCK (calibration)  570f4e01 01 01 01 80    01      01      80
LOCK (force/stop)     570f4e01 01 01 00 00    01      00      00
UNLOCK (force/stop)   570f4e01 01 01 00 80    01      00      80
```

**Byte 5 (our index):** motion mode
- `0x01` = stop at the calibration point (safe, recommended)
- `0x00` = drive to the mechanical stop (risk of damage!)

**Byte 8:** direction
- `0x00` = LOCK
- `0x80` = UNLOCK

**pySwitchbot** uses `00 00` for bytes 5-6 (defaults), which works but may
use different values than ours. Our Wireshark-based implementation is more precise.

**pySwitchbot variant:**
```
UNLOCK_WITHOUT_UNLATCH  570f4e01 01 00 00 a0    (bit 5 in byte 8 = 0xa0)
```
Unlocks the lock without releasing the latch — useful for EU locks with latch mode.

### Information commands (type `0x4f`)

```
GET_INFO (type 7)    570f4f81 07              Full lock status
```

---

## 4. BLE Advertisement (broadcast)

In manufacturer data, the lock status is parsed identically:
```python
LockStatus((mfr_data[7] & 0b01111000) >> 3)  # byte 7 of manufacturer data
```
The same bits 6-3, but from byte 7 of broadcast data instead of byte 1 of the GET_INFO response.

The Lock Ultra device type is registered as `process_lock2` in the pySwitchbot adv_parser.

---

## 5. Encryption

- **Algorithm:** AES-128-CTR
- **Key:** 16 bytes, fetched from the SwitchBot cloud (account required)
- **Key ID:** key identifier (passed in the IV handshake)
- **Nonce:** 4 bytes from the IV handshake response
- **Counter:** auto-incrementing (1 byte)

The encryption key **is not available offline** — it requires a one-time fetch
from the SwitchBot API (`https://api.switch-bot.com`) with an authorization token.
pySwitchbot includes the `get_encryption_key.py` script for this purpose.

---

## 6. Sources and reference implementations

| Project | Language | Lock Ultra status |
|---|---|---|
| **pySwitchbot** (sblibs) | Python | ✅ Supported — the only ref. implementation |
| node-switchbot (OpenWonderLabs) | TypeScript | ⚠️ Partial lock support |
| SwitchBot-MQTT-BLE-ESP32 | C++ (ESP32) | ⚠️ Mesh, not tested with Ultra |
| OpenWonderLabs BLE API | Docs | ❌ No lock documentation |

### pySwitchbot — key files

- `switchbot/devices/lock.py` — `_parse_lock_data()`, commands, statuses
- `switchbot/adv_parser.py` — advertisement parsing, `process_lock2`
- `switchbot/const/lock.py` — `LockStatus` enum (0-7)

---

## 7. Correction history

| Date | Correction |
|---|---|
| 2026-02-02 | Byte 2 is the door state, not "calibration" |
| 2026-02-10 | **CRITICAL FIX:** Lock state from byte 1 bits 6-3 (not byte 4!) |
| 2026-02-10 | Door state — bit 4 instead of exact values 0x00/0x30 |
| 2026-02-10 | Bytes 8-9 are the mechanism encoder position (uint16 BE) |
| 2026-02-10 | Byte 10 — removed the "signed int8 motor position" interpretation |
| 2026-02-10 | JAMMED means statuses 4/5 in byte 1, not a separate flag in bit 5 |
