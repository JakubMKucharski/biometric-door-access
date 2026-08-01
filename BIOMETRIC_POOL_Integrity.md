# Data Resilience Architecture - Biometric System (QCS6490/Yocto)
## Version: High-Performance Inference (Zero-I/O Loop) + Integrity Manager

## 1. Overview

The system prioritizes inference performance (reaction time < 8ms). All data needed for recognition (embeddings) must be verified and loaded into RAM during the boot sequence. Disk operations during inference are forbidden, except for asynchronous update writes.

**The `pool_integrity.py` module** manages on-disk data integrity:
- SHA-256 checksums per slot and for pool.json
- Dual `.tar` backup (mtime-based, no marker file)
- Three-level fallback at startup (verify → backup → nuclear)
- Background worker with a task queue (event-driven + periodic scan)
- Atomic writes of all critical files (tmp + rename + fsync)

## 2. On-Disk Data Structure (UFS)

```
BiometricData/
├── User_1/
│   ├── Anchors/                          ← READ-ONLY, never changes
│   │   ├── Day/
│   │   │   ├── anchor_0.jpg
│   │   │   └── anchor_0.emb
│   │   └── Night/
│   │       └── ...
│   ├── Dynamic/
│   │   ├── Day/
│   │   │   ├── pool.json                 ← metadata + points (atomic write)
│   │   │   ├── pool.json.sha256          ← pool.json hash
│   │   │   ├── slot_00.emb               ← embedding float32[512]
│   │   │   ├── slot_00_aligned.jpg       ← aligned face 112x112
│   │   │   ├── slot_00_raw.jpg           ← original crop
│   │   │   ├── slot_00.sha256            ← JSON with hashes of the triple (.emb + _aligned + _raw)
│   │   │   ├── slot_01.emb
│   │   │   ├── ...
│   │   │   └── backups/
│   │   │       ├── backup_A.tar          ← full pool snapshot
│   │   │       └── backup_B.tar          ← full pool snapshot
│   │   └── Night/
│   │       └── (analogous)
│   └── Queue/                            ← ephemeral, requires no backup
│       ├── Day/
│       └── Night/
└── User_2/
    └── (analogous)
```

### `slot_XX.sha256` file format
```json
{
  "emb": "985dd7b63e09bff518537c3bbe198d0f...",
  "aligned": "c4d72a91cb42594feadd00f3e42f3fea...",
  "raw": "fb84b61b8ea14520e61a2c87d13bb963...",
  "timestamp": "2026-01-31T12:00:00.000000"
}
```

### `pool.json.sha256` file format
```
a1b2c3d4e5f6... (the raw SHA-256 hex digest of the pool.json file)
```

## 3. Module Architecture

```
step5.py (orchestrator)
    ├── pool_integrity.py           ← boot check + background worker
    │     ├── run_boot_check()              synchronous, before load
    │     ├── start_worker()                starts the background thread
    │     ├── queue_slot_updates()          non-blocking, queued
    │     └── shutdown()                    final scan + stop
    │
    └── biometric_pool_manager.py   ← business logic
          └── get_and_clear_changed_slots()  the only new method
```

**Principle:** `biometric_pool_manager.py` knows nothing about the integrity module. It does its own thing — writes files, changes points, tracks which slots changed. `step5.py` connects both modules.

## 4. Write Strategy

### Atomic write (tmp + rename + fsync)
Every critical file is written atomically:
1. Write to `file.tmp`
2. `fsync()` on the .tmp file
3. `os.rename(file.tmp → file)` — atomic on POSIX
4. `fsync()` on the parent directory

**Applies to:** `pool.json`, `queue.json`, `slot_XX.sha256`, `pool.json.sha256`, `backup_X.tar`

**Guarantee:** The file is either old-and-consistent or new-and-consistent — never partially written.

### Slot data writes (PatternSlot.save)
Slot files (.emb, _aligned.jpg, _raw.jpg) are written directly by `cv2.imwrite()` and `numpy.tofile()`. They are not atomic, because:
- After the write, the integrity worker computes the SHA-256 of the triple → atomic write of `slot_XX.sha256`
- If a power cut interrupts the write → the hash will not be updated
- On the next boot: hash ≠ file → slot removed → system safe

### Event-driven hashing
After each economic operation (process_tracker_lost):
1. `biometric_pool_manager.py` writes files and updates `pool.json`
2. `step5.py` fetches the list of changed slots: `get_and_clear_changed_slots()`
3. `step5.py` queues them to the worker: `integrity.queue_slot_updates(user, tod, slots)`
4. The worker in the background: hashes the changed slots → updates `slot_XX.sha256` + `pool.json.sha256`

### Periodic full scan + backup
Every 5 minutes (if there were changes) or every 30 minutes (idle):
1. The worker verifies ALL slots (triple hash vs slot_XX.sha256)
2. Damaged slots → removed from disk + pool.json updated
3. Slots without a checksum → hashed
4. **ONLY AFTER VERIFICATION** → the .tar backup is created (guarantees consistency)

## 5. Boot Sequence

### Phase 1: pool.json integrity (Critical Path)
1. Compute the SHA-256 of `pool.json`
2. Compare with `pool.json.sha256`
3. **OK?** → proceed to Phase 2
4. **FAIL?** → Restore cascade:
   - Check both backups (newer by mtime → older)
   - Verify the tar (does it open? contains pool.json? parses?)
   - Restore → restart from Phase 1
   - Both fail → **NUCLEAR**: wipe the Dynamic pool

### Phase 2: Slot Verification
For every slot with points > 0 in pool.json:
1. Read `slot_XX.sha256`
2. Compute the hash of the triple (.emb + _aligned.jpg + _raw.jpg)
3. Compare
4. **OK** → slot verified
5. **FAIL** → mark as damaged

### Phase 3: Repair and Loading
1. Damaged slots removed (files + zeroing in pool.json)
2. Atomic write of the repaired pool.json
3. `PoolManager.load_all_users()` loads the verified data
4. Start the integrity worker in the background
5. Start video acquisition

## 6. Dual Backup (Dual .tar, mtime-based)

### Structure
```
backups/
  backup_A.tar
  backup_B.tar
```

**No marker file** — eliminating a single point of failure.

### Active backup selection
1. Check the mtime of both files → newer = candidate
2. Verify the newer one (tar opens, contains a valid pool.json)
3. If OK → use the newer one
4. If FAIL → verify the older one → use the older one
5. Both FAIL → nuclear recovery

### Writing a new backup
1. Determine which one is OLDER (that's the one we overwrite)
2. Write to `backup_X.tar.tmp`
3. `fsync()` on the .tmp
4. `os.rename(.tmp → .tar)` — atomic
5. `fsync()` on the directory

**Power loss:**
- Before rename: .tmp damaged, the original tar untouched → OK
- During rename: atomic on POSIX → either old or new
- After rename: the new backup is current, the other one is older but consistent → OK

### Backup contents
- `pool.json`
- `pool.json.sha256`
- `slot_XX.emb` / `_aligned.jpg` / `_raw.jpg` (active slots)
- `slot_XX.sha256`
- **Does NOT contain:** Anchors/ (read-only), Queue/ (ephemeral), backups/ (recursion)

## 7. "Power Cut" Error Handling

| Situation | Effect at startup | Automatic Action |
| :--- | :--- | :--- |
| **Power cut during a slot write** | Slot files partially written. SHA-256 not updated (the worker didn't get the signal). | Boot check: hash ≠ sha256 → slot removed. The system starts with N-1 patterns. |
| **Power cut during a pool.json write** | Atomic write → the file is either old or new, never truncated. | The old pool.json survives. The hash may not match → restore from backup. |
| **Power cut while creating a backup** | Atomic write → .tar.tmp damaged, the original .tar untouched. | The system uses the other backup. |
| **Power cut after a write, before hashing** | Slot written, but sha256 is stale. | The periodic scan will detect it at the next run → repair or remove. |
| **Both backups damaged** | Rare case (double fail). | Nuclear recovery: wipe the Dynamic pool. The system starts from Anchors. The filling economy rebuilds the pool naturally (cold start → 10k/slot). |

## 8. Nuclear Recovery

The last resort when both backups are damaged:

1. **Wipe** the entire `Dynamic/Day/` (or Night) directory — all data files and checksums
2. **Do NOT touch:** `Anchors/` (our fallback), `Queue/` (ephemeral), `backups/` (forensics)
3. The system starts with **Anchors only** as the sole recognition source
4. The Dynamic pool is empty → **filling mode** (total < 100k)
5. The first tracker recognized by an Anchor → Shame → Queue fill → new slots at 10k pts
6. After a few trackers the pool is operational again

## 9. Integration with step5.py

### Boot
```python
# 1. Integrity check (before load_all_users)
integrity = PoolIntegrityManager(pool_base_dir)
integrity.run_boot_check()

# 2. Load verified data
pool_manager = BiometricPoolManager(pool_base_dir, _config)
pool_manager.load_all_users()

# 3. Start background worker
integrity.start_worker()
```

### Runtime (on_tracker_lost)
```python
def _on_tracker_lost(self, tracker):
    # ... door/switchbot logic ...

    # Fetch info from the voting buffer BEFORE processing
    buffer = self.pool_manager.voting_buffers.get(tracker_id)
    user_name = buffer.user_name
    time_of_day = 'day' if buffer.time_of_day == 'twilight' else buffer.time_of_day

    # Economy + flush
    transferred = self.pool_manager.process_tracker_lost(tracker_id)

    # Fetch the changed slots and queue them to integrity
    user_pool = self.pool_manager.users.get(user_name)
    if user_pool:
        changed = user_pool.get_and_clear_changed_slots(time_of_day)
        if changed:
            self.integrity.queue_slot_updates(user_name, time_of_day, changed)
```

### Shutdown
```python
integrity.shutdown()  # Final scan + backup, then stop worker
```

## 10. Background Worker — Task Merging

The worker accepts tasks through a queue. If it's busy, tasks accumulate:

```
Incoming: (User_1, day, {3, 7})     ← worker busy
Incoming: (User_1, day, {12, 18})   ← worker busy
→ Merge: (User_1, day, {3, 7, 12, 18})
→ The worker processes everything in a single pass
```

**Task types:**
- `SLOT_UPDATE` — hash the changed slots (event-driven, after a write)
- `FULL_SCAN` — verify everything + backup (periodic or on-demand)
- `SHUTDOWN` — final scan + stop

## 11. Performance on the QCS6490

- **Boot check:** SHA-256 of small files (.emb = 2KB, .jpg = 5-30KB) on UFS 3.1 → fractions of a second even for 25 slots
- **Event-driven hashing:** Executed in the background by the worker thread, does not block inference
- **Periodic scan + backup:** Every 5-30 minutes, in the background, on cores 0-3 (system cores)
- **Inference:** Everything in RAM, zero I/O — nanosecond access times
- **Threads:**
  - Cores 0-3: System, UI, SaveManager, **IntegrityWorker**
  - Cores 4-7 (Performance): Inference loop, video preprocessing, NPU delegate

## 12. Changes in biometric_pool_manager.py

Minimal modifications (no new dependencies on integrity):

1. **Atomic JSON writes:** `pool.json` and `queue.json` written via `atomic_write_json()` (tmp + rename + fsync) instead of plain `open()`/`write()`
2. **Changed slot tracking:** `DynamicPool._changed_slots: Set[int]` — populated in `replace_pattern()` and `apply_shame_penalty()`
3. **New method:** `UserPool.get_and_clear_changed_slots(time_of_day)` → returns and clears the set

## 13. Files

| File | Role | Changes |
| :--- | :--- | :--- |
| `pool_integrity.py` | **NEW** — integrity check, backup, background worker | Entire file new |
| `biometric_pool_manager.py` | Business logic | Atomic writes + changed slot tracking |
| `step5.py` | Orchestrator | Integration: boot check + queue_slot_updates + shutdown |
| `config.yaml` | Configuration | No changes |

## 14. Dependencies

Exclusively Python 3.10 stdlib (available on Yocto):
- `hashlib` — SHA-256
- `tarfile` — .tar backup
- `shutil` — file operations
- `json` — serialization
- `os` — fsync, rename
- `threading` — background worker
- `queue` — task queue
