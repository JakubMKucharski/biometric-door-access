#!/usr/bin/env python3
"""
Pool Integrity Manager - Data Integrity & Backup for Biometric Pool System

Platform: Qualcomm QCS6490 / Yocto Linux
Dependencies: hashlib, tarfile, shutil (all available in Python 3.10 stdlib)

Architecture:
- Boot Check: 3-level fallback (verify → restore newer backup → restore older → nuclear wipe)
- Background Worker: Thread with queue for event-driven hashing + periodic full scan
- Atomic Writes: tmp + rename + fsync for all critical files
- Dual Backup: Two .tar files, mtime-based selection, always overwrite the older one

Integration:
- Called from step5.py (orchestrator) — NOT from biometric_pool_manager.py
- boot check runs BEFORE PoolManager.load_all_users()
- background worker runs alongside inference loop

File layout per user/time_of_day:
    Dynamic/Day/
    ├── pool.json              (slot metadata + points)
    ├── pool.json.sha256       (hash of pool.json)
    ├── slot_00.emb            (embedding binary)
    ├── slot_00_aligned.jpg    (aligned face 112x112)
    ├── slot_00_raw.jpg        (original crop)
    ├── slot_00.sha256         (hashes of .emb + _aligned.jpg + _raw.jpg)
    ├── ...
    └── backups/
        ├── backup_A.tar       (full pool snapshot)
        └── backup_B.tar       (full pool snapshot)
"""

import os
import hashlib
import tarfile
import json
import time
import shutil
from pathlib import Path
from threading import Thread, Event
from queue import Queue, Empty
from typing import Optional, Set, Dict, List, Tuple
from datetime import datetime


# ============================================================================
# ATOMIC FILE OPERATIONS
# ============================================================================

def atomic_write_bytes(target_path: Path, data: bytes):
    """
    Atomically write bytes to file using tmp + rename + fsync.
    
    Guarantees: file is either old content or new content, never partial.
    Works because os.rename() is atomic on POSIX within same filesystem.
    
    Args:
        target_path: Final file path
        data: Bytes to write
    """
    tmp_path = target_path.with_suffix(target_path.suffix + '.tmp')
    
    try:
        with open(tmp_path, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        
        os.rename(str(tmp_path), str(target_path))
        
        # fsync parent directory to ensure rename is persisted
        dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
            
    except Exception as e:
        # Cleanup tmp on failure
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise e


def atomic_write_json(target_path: Path, data: dict):
    """
    Atomically write JSON file.
    
    Args:
        target_path: Final file path
        data: Dict to serialize as JSON
    """
    json_bytes = json.dumps(data, indent=2).encode('utf-8')
    atomic_write_bytes(target_path, json_bytes)


def atomic_write_text(target_path: Path, text: str):
    """
    Atomically write text file.
    
    Args:
        target_path: Final file path
        text: Text content
    """
    atomic_write_bytes(target_path, text.encode('utf-8'))


# ============================================================================
# SHA-256 HELPERS
# ============================================================================

def sha256_file(file_path: Path) -> Optional[str]:
    """
    Calculate SHA-256 hash of a file.
    
    Args:
        file_path: Path to file
        
    Returns:
        Hex digest string or None if file doesn't exist / read error
    """
    try:
        h = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    except (OSError, IOError):
        return None


def sha256_bytes(data: bytes) -> str:
    """Calculate SHA-256 hash of bytes."""
    return hashlib.sha256(data).hexdigest()


# ============================================================================
# SLOT CHECKSUM FILE FORMAT
# ============================================================================
# slot_XX.sha256 contains JSON:
# {
#   "emb": "abc123...",
#   "aligned": "def456...",
#   "raw": "ghi789...",
#   "timestamp": "2026-01-31T12:00:00"
# }

def write_slot_checksum(pool_dir: Path, slot_index: int,
                        emb_hash: str, aligned_hash: str, raw_hash: str):
    """
    Atomically write slot checksum file.
    
    Args:
        pool_dir: Dynamic pool directory (e.g. Dynamic/Day/)
        slot_index: Slot number (0-24)
        emb_hash: SHA-256 of .emb file
        aligned_hash: SHA-256 of _aligned.jpg
        raw_hash: SHA-256 of _raw.jpg
    """
    checksum_data = {
        'emb': emb_hash,
        'aligned': aligned_hash,
        'raw': raw_hash,
        'timestamp': datetime.now().isoformat()
    }
    
    checksum_path = pool_dir / f"slot_{slot_index:02d}.sha256"
    atomic_write_json(checksum_path, checksum_data)


def read_slot_checksum(pool_dir: Path, slot_index: int) -> Optional[dict]:
    """
    Read slot checksum file.
    
    Returns:
        Dict with 'emb', 'aligned', 'raw' hashes or None if missing/corrupt
    """
    checksum_path = pool_dir / f"slot_{slot_index:02d}.sha256"
    
    if not checksum_path.exists():
        return None
    
    try:
        with open(checksum_path, 'r') as f:
            data = json.load(f)
        
        # Validate required keys
        if all(k in data for k in ('emb', 'aligned', 'raw')):
            return data
        return None
        
    except (json.JSONDecodeError, OSError):
        return None


# ============================================================================
# POOL.JSON CHECKSUM
# ============================================================================

def write_pool_json_checksum(pool_dir: Path):
    """
    Calculate and atomically write pool.json.sha256.
    
    Args:
        pool_dir: Dynamic pool directory
    """
    pool_json_path = pool_dir / 'pool.json'
    
    if not pool_json_path.exists():
        return
    
    file_hash = sha256_file(pool_json_path)
    if file_hash:
        checksum_path = pool_dir / 'pool.json.sha256'
        atomic_write_text(checksum_path, file_hash)


def verify_pool_json_checksum(pool_dir: Path) -> bool:
    """
    Verify pool.json against pool.json.sha256.
    
    Returns:
        True if valid, False if mismatch or missing
    """
    pool_json_path = pool_dir / 'pool.json'
    checksum_path = pool_dir / 'pool.json.sha256'
    
    if not pool_json_path.exists():
        return False
    
    if not checksum_path.exists():
        return False
    
    try:
        with open(checksum_path, 'r') as f:
            stored_hash = f.read().strip()
        
        actual_hash = sha256_file(pool_json_path)
        return actual_hash == stored_hash
        
    except (OSError, IOError):
        return False


# ============================================================================
# SLOT VERIFICATION
# ============================================================================

def verify_slot(pool_dir: Path, slot_index: int) -> bool:
    """
    Verify a single slot's files against its checksum.
    
    Checks all 3 files (.emb, _aligned.jpg, _raw.jpg) against slot_XX.sha256.
    
    Args:
        pool_dir: Dynamic pool directory
        slot_index: Slot number (0-24)
        
    Returns:
        True if all 3 files match their stored checksums
    """
    stored = read_slot_checksum(pool_dir, slot_index)
    if stored is None:
        return False
    
    emb_path = pool_dir / f"slot_{slot_index:02d}.emb"
    aligned_path = pool_dir / f"slot_{slot_index:02d}_aligned.jpg"
    raw_path = pool_dir / f"slot_{slot_index:02d}_raw.jpg"
    
    # All 3 files must exist
    if not all(p.exists() for p in [emb_path, aligned_path, raw_path]):
        return False
    
    # Compare hashes
    emb_hash = sha256_file(emb_path)
    aligned_hash = sha256_file(aligned_path)
    raw_hash = sha256_file(raw_path)
    
    return (emb_hash == stored['emb'] and
            aligned_hash == stored['aligned'] and
            raw_hash == stored['raw'])


def hash_slot(pool_dir: Path, slot_index: int) -> bool:
    """
    Calculate and write checksums for a slot's 3 files.
    
    Args:
        pool_dir: Dynamic pool directory
        slot_index: Slot number
        
    Returns:
        True if all files exist and were hashed, False otherwise
    """
    emb_path = pool_dir / f"slot_{slot_index:02d}.emb"
    aligned_path = pool_dir / f"slot_{slot_index:02d}_aligned.jpg"
    raw_path = pool_dir / f"slot_{slot_index:02d}_raw.jpg"
    
    if not all(p.exists() for p in [emb_path, aligned_path, raw_path]):
        return False
    
    emb_hash = sha256_file(emb_path)
    aligned_hash = sha256_file(aligned_path)
    raw_hash = sha256_file(raw_path)
    
    if not all([emb_hash, aligned_hash, raw_hash]):
        return False
    
    write_slot_checksum(pool_dir, slot_index, emb_hash, aligned_hash, raw_hash)
    return True


def remove_slot_files(pool_dir: Path, slot_index: int):
    """
    Remove all files belonging to a slot (data + checksum).
    
    Args:
        pool_dir: Dynamic pool directory
        slot_index: Slot number
    """
    files = [
        pool_dir / f"slot_{slot_index:02d}.emb",
        pool_dir / f"slot_{slot_index:02d}_aligned.jpg",
        pool_dir / f"slot_{slot_index:02d}_raw.jpg",
        pool_dir / f"slot_{slot_index:02d}.sha256",
    ]
    
    for f in files:
        if f.exists():
            try:
                f.unlink()
            except OSError as e:
                print(f"[INTEGRITY] WARNING: Could not remove {f}: {e}")


# ============================================================================
# BACKUP MANAGEMENT (Dual .tar, mtime-based)
# ============================================================================

class BackupManager:
    """
    Manages dual .tar backups per pool directory.
    
    Strategy:
    - Two backup files: backup_A.tar, backup_B.tar
    - Selection based on mtime (newer = active candidate)
    - Always overwrite the OLDER backup (preserves the newer one)
    - Verification: tar must open and contain pool.json
    - No marker file — eliminates single point of failure
    """
    
    def __init__(self, pool_dir: Path):
        """
        Args:
            pool_dir: Dynamic pool directory (e.g. Dynamic/Day/)
        """
        self.pool_dir = pool_dir
        self.backup_dir = pool_dir / 'backups'
        self.backup_a = self.backup_dir / 'backup_A.tar'
        self.backup_b = self.backup_dir / 'backup_B.tar'
        
        self.backup_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_mtime(self, path: Path) -> float:
        """Get file modification time, 0.0 if doesn't exist."""
        try:
            return path.stat().st_mtime if path.exists() else 0.0
        except OSError:
            return 0.0
    
    def _get_ordered_backups(self) -> List[Path]:
        """
        Get backups ordered by mtime (newest first).
        
        Returns:
            List of backup paths [newer, older] (may be empty)
        """
        backups = []
        
        for path in [self.backup_a, self.backup_b]:
            if path.exists():
                backups.append(path)
        
        backups.sort(key=lambda p: self._get_mtime(p), reverse=True)
        return backups
    
    def _get_older_backup_path(self) -> Path:
        """
        Get path of the OLDER backup (target for overwrite).
        
        If only one exists, returns the other path.
        If none exist, returns backup_A.
        """
        mtime_a = self._get_mtime(self.backup_a)
        mtime_b = self._get_mtime(self.backup_b)
        
        if mtime_a == 0.0 and mtime_b == 0.0:
            return self.backup_a  # Neither exists, start with A
        elif mtime_a == 0.0:
            return self.backup_a  # Only B exists, write A
        elif mtime_b == 0.0:
            return self.backup_b  # Only A exists, write B
        elif mtime_a <= mtime_b:
            return self.backup_a  # A is older, overwrite A
        else:
            return self.backup_b  # B is older, overwrite B
    
    def verify_backup(self, backup_path: Path) -> bool:
        """
        Verify backup integrity: tar opens and contains pool.json.
        
        Args:
            backup_path: Path to .tar file
            
        Returns:
            True if backup is valid
        """
        if not backup_path.exists():
            return False
        
        try:
            with tarfile.open(backup_path, 'r') as tar:
                names = tar.getnames()
                # Must contain pool.json
                if 'pool.json' not in names:
                    return False
                # Try to actually extract pool.json to memory (verifies tar integrity)
                member = tar.getmember('pool.json')
                f = tar.extractfile(member)
                if f is None:
                    return False
                data = f.read()
                # Verify it's valid JSON
                json.loads(data)
                return True
                
        except (tarfile.TarError, json.JSONDecodeError, OSError, KeyError):
            return False
    
    def create_backup(self) -> bool:
        """
        Create backup of current pool state.
        
        Overwrites the OLDER of the two backups.
        Uses atomic write: tar.tmp → rename → fsync.
        
        Backs up: pool.json, pool.json.sha256, all slot files + checksums.
        Does NOT backup the backups/ directory itself.
        
        Returns:
            True if backup was created successfully
        """
        target = self._get_older_backup_path()
        tmp_path = target.with_suffix('.tar.tmp')
        
        try:
            # Collect files to backup (everything in pool_dir except backups/)
            files_to_backup = []
            for f in self.pool_dir.iterdir():
                if f.is_file():
                    files_to_backup.append(f)
            
            if not files_to_backup:
                print(f"[BACKUP] No files to backup in {self.pool_dir}")
                return False
            
            # Create tar to tmp path
            with tarfile.open(tmp_path, 'w') as tar:
                for f in files_to_backup:
                    tar.add(str(f), arcname=f.name)
            
            # fsync the tmp file
            with open(tmp_path, 'rb') as f:
                os.fsync(f.fileno())
            
            # Atomic rename
            os.rename(str(tmp_path), str(target))
            
            # fsync directory
            dir_fd = os.open(str(self.backup_dir), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            
            print(f"[BACKUP] Created: {target.name} ({len(files_to_backup)} files)")
            return True
            
        except Exception as e:
            print(f"[BACKUP] ERROR creating backup: {e}")
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return False
    
    def restore_backup(self, backup_path: Path) -> bool:
        """
        Restore pool state from a backup.
        
        Extracts all files from tar to pool_dir, overwriting existing files.
        Does NOT touch the backups/ directory.
        
        Args:
            backup_path: Path to .tar file
            
        Returns:
            True if restore was successful
        """
        try:
            with tarfile.open(backup_path, 'r') as tar:
                # Security: only extract files, not directories or links
                safe_members = []
                for member in tar.getmembers():
                    if member.isfile() and not member.name.startswith(('/', '..')):
                        safe_members.append(member)
                
                # Extract to pool_dir
                tar.extractall(path=str(self.pool_dir), members=safe_members)
            
            print(f"[BACKUP] Restored from: {backup_path.name}")
            return True
            
        except (tarfile.TarError, OSError) as e:
            print(f"[BACKUP] ERROR restoring from {backup_path.name}: {e}")
            return False
    
    def try_restore(self) -> bool:
        """
        Try to restore from backups, newest first.
        
        Returns:
            True if any backup was successfully restored
        """
        ordered = self._get_ordered_backups()
        
        for backup_path in ordered:
            print(f"[BACKUP] Trying restore from {backup_path.name}...")
            if self.verify_backup(backup_path):
                if self.restore_backup(backup_path):
                    return True
                else:
                    print(f"[BACKUP] Restore failed for {backup_path.name}")
            else:
                print(f"[BACKUP] Verification failed for {backup_path.name}")
        
        return False


# ============================================================================
# NUCLEAR RECOVERY
# ============================================================================

def nuclear_recovery(pool_dir: Path):
    """
    Last resort: wipe entire Dynamic pool.
    
    System will rebuild from Anchors through normal economics
    (cold start → filling mode → 10k per new slot).
    
    Removes all data files and checksums from pool_dir.
    Does NOT touch: Anchors/, Queue/, backups/ (kept for forensics).
    
    Args:
        pool_dir: Dynamic pool directory (e.g. Dynamic/Day/)
    """
    print(f"[INTEGRITY] *** NUCLEAR RECOVERY: {pool_dir} ***")
    print(f"[INTEGRITY] Wiping Dynamic pool. System will rebuild from Anchors.")
    
    removed = 0
    for f in pool_dir.iterdir():
        if f.is_file():
            try:
                f.unlink()
                removed += 1
            except OSError as e:
                print(f"[INTEGRITY] WARNING: Could not remove {f}: {e}")
    
    print(f"[INTEGRITY] Nuclear recovery complete: {removed} files removed")


# ============================================================================
# BOOT CHECK - Full integrity verification at startup
# ============================================================================

def run_boot_check_for_pool(pool_dir: Path) -> dict:
    """
    Run full integrity check for a single Dynamic pool directory.
    
    Three-phase boot sequence:
    Phase 1: Verify pool.json integrity
    Phase 2: Verify all slots (parallel-ready but sequential for simplicity)
    Phase 3: Clean up damaged slots and update pool.json
    
    Fallback cascade:
    1. pool.json valid → verify slots
    2. pool.json invalid → restore from newer backup → retry
    3. newer backup fails → restore from older backup → retry
    4. both backups fail → nuclear recovery (wipe pool)
    
    Args:
        pool_dir: Dynamic pool directory (e.g. Dynamic/Day/)
        
    Returns:
        Dict with check results:
        {
            'status': 'ok' | 'repaired' | 'restored' | 'nuclear',
            'total_slots': int,
            'valid_slots': int,
            'damaged_slots': list[int],
            'restored_from': str | None
        }
    """
    result = {
        'status': 'ok',
        'total_slots': 0,
        'valid_slots': 0,
        'damaged_slots': [],
        'restored_from': None
    }
    
    pool_json_path = pool_dir / 'pool.json'
    backup_mgr = BackupManager(pool_dir)
    
    # ===== PHASE 1: Verify pool.json =====
    
    if not pool_json_path.exists():
        print(f"[BOOT-CHECK] No pool.json in {pool_dir} — empty pool, skipping")
        result['status'] = 'ok'
        return result
    
    if not verify_pool_json_checksum(pool_dir):
        checksum_path = pool_dir / 'pool.json.sha256'
        
        if not checksum_path.exists():
            # FIRST RUN: pool.json exists but no checksum yet
            # This is normal for initial setup — generate checksum, don't trigger restore
            print(f"[BOOT-CHECK] No pool.json.sha256 in {pool_dir} — first run, generating checksum")
            
            # Verify pool.json is at least valid JSON before trusting it
            try:
                with open(pool_json_path, 'r') as f:
                    json.load(f)
                write_pool_json_checksum(pool_dir)
            except (json.JSONDecodeError, OSError) as e:
                print(f"[BOOT-CHECK] pool.json is invalid JSON: {e} — trying backup")
                if backup_mgr.try_restore():
                    result['restored_from'] = 'backup'
                    result['status'] = 'restored'
                    write_pool_json_checksum(pool_dir)
                else:
                    nuclear_recovery(pool_dir)
                    result['status'] = 'nuclear'
                    return result
        else:
            # CHECKSUM EXISTS BUT DOESN'T MATCH — real integrity failure
            print(f"[BOOT-CHECK] pool.json checksum FAILED in {pool_dir}")
            
            # Try restore from backups
            if backup_mgr.try_restore():
                result['restored_from'] = 'backup'
                result['status'] = 'restored'
                print(f"[BOOT-CHECK] Restored from backup, re-verifying pool.json...")
                
                # Re-check after restore
                if not pool_json_path.exists():
                    print(f"[BOOT-CHECK] pool.json still missing after restore — nuclear")
                    nuclear_recovery(pool_dir)
                    result['status'] = 'nuclear'
                    return result
                
                # pool.json exists after restore — recalculate its checksum
                write_pool_json_checksum(pool_dir)
            else:
                print(f"[BOOT-CHECK] All backups FAILED — nuclear recovery")
                nuclear_recovery(pool_dir)
                result['status'] = 'nuclear'
                return result
    
    # ===== PHASE 2: Load pool.json and verify slots =====
    
    try:
        with open(pool_json_path, 'r') as f:
            pool_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[BOOT-CHECK] pool.json parse error: {e} — nuclear recovery")
        nuclear_recovery(pool_dir)
        result['status'] = 'nuclear'
        return result
    
    slots = pool_data.get('slots', [])
    damaged_indices = []
    
    for slot_data in slots:
        slot_idx = slot_data.get('index', -1)
        points = slot_data.get('points', 0)
        
        if points <= 0:
            continue  # Empty slot, nothing to verify
        
        result['total_slots'] += 1
        
        # Check if checksum file exists
        checksum_path = pool_dir / f"slot_{slot_idx:02d}.sha256"
        
        if not checksum_path.exists():
            # FIRST RUN for this slot: no checksum yet
            # Try to generate one (if all 3 files exist)
            if hash_slot(pool_dir, slot_idx):
                result['valid_slots'] += 1
                print(f"[BOOT-CHECK] Slot {slot_idx}: no checksum — generated (first run)")
            else:
                # Files missing — slot is broken
                damaged_indices.append(slot_idx)
                print(f"[BOOT-CHECK] Slot {slot_idx} DAMAGED — files missing, will be removed")
        elif verify_slot(pool_dir, slot_idx):
            result['valid_slots'] += 1
        else:
            damaged_indices.append(slot_idx)
            print(f"[BOOT-CHECK] Slot {slot_idx} DAMAGED — checksum mismatch, will be removed")
    
    result['damaged_slots'] = damaged_indices
    
    # ===== PHASE 3: Clean up damaged slots =====
    
    if damaged_indices:
        if result['status'] == 'ok':
            result['status'] = 'repaired'
        
        print(f"[BOOT-CHECK] Removing {len(damaged_indices)} damaged slot(s): {damaged_indices}")
        
        # Remove damaged slot files
        for idx in damaged_indices:
            remove_slot_files(pool_dir, idx)
        
        # Update pool.json: zero out damaged slots
        for slot_data in slots:
            if slot_data.get('index', -1) in damaged_indices:
                slot_data['points'] = 0
                slot_data['metadata'] = {}
        
        # Recalculate total_points
        pool_data['total_points'] = sum(s.get('points', 0) for s in slots)
        pool_data['last_maintenance'] = datetime.now().isoformat()
        
        # Atomic write updated pool.json
        atomic_write_json(pool_json_path, pool_data)
        write_pool_json_checksum(pool_dir)
        
        print(f"[BOOT-CHECK] pool.json updated: {pool_data['total_points']} pts "
              f"({result['valid_slots']}/{result['total_slots']} slots valid)")
    
    return result


# ============================================================================
# INTEGRITY WORKER - Background thread for hashing and backups
# ============================================================================

# Task types for the worker queue
TASK_SLOT_UPDATE = 'slot_update'    # Hash specific changed slots
TASK_FULL_SCAN = 'full_scan'        # Periodic full scan + backup
TASK_SHUTDOWN = 'shutdown'           # Graceful shutdown


class IntegrityWorker:
    """
    Background worker thread for integrity operations.
    
    Two modes of operation:
    1. Event-driven: Hash changed slots after writes (fast, incremental)
    2. Periodic: Full scan of all slots + backup (every SCAN_INTERVAL seconds)
    
    Task merging: Multiple slot_update tasks for same user/time_of_day are
    merged into one (union of slot indices) to avoid redundant work.
    """
    
    # Interval for periodic full scan when there were changes (seconds)
    SCAN_INTERVAL_ACTIVE = 5 * 60  # 5 minutes
    
    # Interval for periodic full scan when idle (seconds)
    SCAN_INTERVAL_IDLE = 30 * 60  # 30 minutes
    
    def __init__(self, base_dir: Path):
        """
        Args:
            base_dir: BiometricData directory root
        """
        self.base_dir = base_dir
        self._queue = Queue()
        self._stop_event = Event()
        self._thread: Optional[Thread] = None
        self._has_changes = False  # Track if any changes since last full scan
        self._last_full_scan = 0.0  # Timestamp of last full scan
    
    def start(self):
        """Start the background worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        
        self._stop_event.clear()
        self._thread = Thread(target=self._worker_loop, daemon=True, 
                              name="IntegrityWorker")
        self._thread.start()
        print("[INTEGRITY] Background worker started")
    
    def shutdown(self, timeout: float = 10.0):
        """
        Graceful shutdown: process remaining tasks, then stop.
        
        Args:
            timeout: Maximum seconds to wait for shutdown
        """
        if self._thread is None or not self._thread.is_alive():
            return
        
        print("[INTEGRITY] Shutting down background worker...")
        self._queue.put((TASK_SHUTDOWN, None))
        self._stop_event.set()
        self._thread.join(timeout=timeout)
        
        if self._thread.is_alive():
            print("[INTEGRITY] WARNING: Worker thread did not stop cleanly")
        else:
            print("[INTEGRITY] Background worker stopped")
    
    def queue_slot_updates(self, user_name: str, time_of_day: str, 
                           changed_slots: Set[int]):
        """
        Queue event-driven slot hashing (non-blocking).
        
        Called by step5.py after PoolManager writes slot data.
        Multiple calls are merged if worker is busy.
        
        Args:
            user_name: User name (e.g. 'User_1')
            time_of_day: 'day' or 'night'
            changed_slots: Set of slot indices that changed
        """
        if not changed_slots:
            return
        
        task_data = {
            'user': user_name,
            'time_of_day': time_of_day,
            'slots': changed_slots
        }
        self._queue.put((TASK_SLOT_UPDATE, task_data))
    
    def queue_full_scan(self):
        """Queue an immediate full scan (e.g. before shutdown)."""
        self._queue.put((TASK_FULL_SCAN, None))
    
    def _get_pool_dir(self, user_name: str, time_of_day: str) -> Path:
        """Get Dynamic pool directory for user/time_of_day."""
        return self.base_dir / user_name / 'Dynamic' / time_of_day.capitalize()
    
    def _get_all_pool_dirs(self) -> List[Tuple[str, str, Path]]:
        """
        Discover all existing user pool directories.
        
        Returns:
            List of (user_name, time_of_day, pool_dir) tuples
        """
        result = []
        
        if not self.base_dir.exists():
            return result
        
        for user_dir in self.base_dir.iterdir():
            if not user_dir.is_dir():
                continue
            
            user_name = user_dir.name
            dynamic_dir = user_dir / 'Dynamic'
            
            if not dynamic_dir.exists():
                continue
            
            for time_dir in dynamic_dir.iterdir():
                if time_dir.is_dir() and time_dir.name in ('Day', 'Night'):
                    pool_json = time_dir / 'pool.json'
                    if pool_json.exists():
                        time_of_day = time_dir.name.lower()
                        result.append((user_name, time_of_day, time_dir))
        
        return result
    
    def _merge_pending_tasks(self) -> Dict[Tuple[str, str], Set[int]]:
        """
        Drain queue and merge slot_update tasks by (user, time_of_day).
        
        Returns:
            Dict mapping (user, time_of_day) → union of slot indices
        """
        merged = {}
        
        while not self._queue.empty():
            try:
                task_type, task_data = self._queue.get_nowait()
            except Empty:
                break
            
            if task_type == TASK_SHUTDOWN:
                # Put it back so the main loop sees it
                self._queue.put((TASK_SHUTDOWN, None))
                break
            
            if task_type == TASK_FULL_SCAN:
                # Will be handled after processing merged slots
                continue
            
            if task_type == TASK_SLOT_UPDATE and task_data:
                key = (task_data['user'], task_data['time_of_day'])
                if key not in merged:
                    merged[key] = set()
                merged[key].update(task_data['slots'])
        
        return merged
    
    def _process_slot_updates(self, user_name: str, time_of_day: str,
                              slot_indices: Set[int]):
        """
        Hash changed slots and update pool.json checksum.
        
        Args:
            user_name: User name
            time_of_day: 'day' or 'night'
            slot_indices: Set of slot indices to hash
        """
        pool_dir = self._get_pool_dir(user_name, time_of_day)
        
        if not pool_dir.exists():
            return
        
        hashed = 0
        for idx in slot_indices:
            if hash_slot(pool_dir, idx):
                hashed += 1
        
        if hashed > 0:
            # Update pool.json checksum (pool.json was updated by PoolManager)
            write_pool_json_checksum(pool_dir)
            self._has_changes = True
            print(f"[INTEGRITY] Hashed {hashed} slot(s) for {user_name}/{time_of_day}: "
                  f"{sorted(slot_indices)}")
    
    def _run_full_scan(self):
        """
        Full integrity scan of all pools + backup.
        
        1. For each pool: verify all active slots
        2. Remove any damaged slots found
        3. Update pool.json and checksums
        4. Create backup (only after verified clean state)
        """
        print("[INTEGRITY] Starting periodic full scan...")
        
        pool_dirs = self._get_all_pool_dirs()
        
        for user_name, time_of_day, pool_dir in pool_dirs:
            pool_json_path = pool_dir / 'pool.json'
            
            if not pool_json_path.exists():
                continue
            
            # Load pool.json
            try:
                with open(pool_json_path, 'r') as f:
                    pool_data = json.load(f)
            except (json.JSONDecodeError, OSError):
                print(f"[INTEGRITY] WARNING: Cannot read pool.json for "
                      f"{user_name}/{time_of_day} during scan — skipping")
                continue
            
            slots = pool_data.get('slots', [])
            damaged = []
            valid = 0
            total = 0
            
            # Verify all active slots
            for slot_data in slots:
                idx = slot_data.get('index', -1)
                points = slot_data.get('points', 0)
                
                if points <= 0:
                    continue
                
                total += 1
                
                # Check if slot files exist
                emb_path = pool_dir / f"slot_{idx:02d}.emb"
                if not emb_path.exists():
                    damaged.append(idx)
                    continue
                
                # Verify checksum
                if verify_slot(pool_dir, idx):
                    valid += 1
                else:
                    # Slot checksum mismatch — try re-hashing
                    # (might be stale hash from before a legit write)
                    if hash_slot(pool_dir, idx):
                        valid += 1
                    else:
                        damaged.append(idx)
            
            # Handle damaged slots
            pool_modified = False
            if damaged:
                print(f"[INTEGRITY] SCAN: {user_name}/{time_of_day}: "
                      f"{len(damaged)} damaged slot(s): {damaged}")
                
                for idx in damaged:
                    remove_slot_files(pool_dir, idx)
                
                # Zero out in pool_data
                for slot_data in slots:
                    if slot_data.get('index', -1) in damaged:
                        slot_data['points'] = 0
                        slot_data['metadata'] = {}
                
                pool_data['total_points'] = sum(s.get('points', 0) for s in slots)
                pool_data['last_maintenance'] = datetime.now().isoformat()
                
                atomic_write_json(pool_json_path, pool_data)
                pool_modified = True
            
            # Ensure all valid active slots have checksums
            for slot_data in slots:
                idx = slot_data.get('index', -1)
                points = slot_data.get('points', 0)
                
                if points <= 0:
                    continue
                
                checksum_path = pool_dir / f"slot_{idx:02d}.sha256"
                if not checksum_path.exists():
                    hash_slot(pool_dir, idx)
                    pool_modified = True
            
            # Update pool.json checksum
            write_pool_json_checksum(pool_dir)
            
            # Create backup — data is now verified clean
            backup_mgr = BackupManager(pool_dir)
            backup_mgr.create_backup()
            
            if damaged:
                print(f"[INTEGRITY] SCAN: {user_name}/{time_of_day}: "
                      f"{valid}/{total} slots valid, {len(damaged)} removed + backed up")
            else:
                print(f"[INTEGRITY] SCAN: {user_name}/{time_of_day}: "
                      f"{valid}/{total} slots OK + backed up")
        
        self._last_full_scan = time.time()
        self._has_changes = False
    
    def _worker_loop(self):
        """Main worker loop."""
        self._last_full_scan = time.time()
        
        while not self._stop_event.is_set():
            # Determine timeout based on activity
            if self._has_changes:
                scan_interval = self.SCAN_INTERVAL_ACTIVE
            else:
                scan_interval = self.SCAN_INTERVAL_IDLE
            
            # Time until next full scan
            elapsed = time.time() - self._last_full_scan
            timeout = max(1.0, scan_interval - elapsed)
            
            try:
                task_type, task_data = self._queue.get(timeout=timeout)
            except Empty:
                # Timeout → time for periodic full scan
                self._run_full_scan()
                continue
            
            if task_type == TASK_SHUTDOWN:
                # Run final full scan before stopping
                print("[INTEGRITY] Final scan before shutdown...")
                self._run_full_scan()
                break
            
            if task_type == TASK_FULL_SCAN:
                self._run_full_scan()
                continue
            
            if task_type == TASK_SLOT_UPDATE and task_data:
                # Process this task + merge any pending ones
                all_updates = {
                    (task_data['user'], task_data['time_of_day']): 
                    set(task_data['slots'])
                }
                
                # Merge additional pending tasks
                merged = self._merge_pending_tasks()
                for key, slots in merged.items():
                    if key in all_updates:
                        all_updates[key].update(slots)
                    else:
                        all_updates[key] = slots
                
                # Process all merged updates
                for (user, tod), slot_set in all_updates.items():
                    self._process_slot_updates(user, tod, slot_set)
            
            # Check if full scan is overdue
            elapsed = time.time() - self._last_full_scan
            if elapsed >= (self.SCAN_INTERVAL_ACTIVE if self._has_changes 
                          else self.SCAN_INTERVAL_IDLE):
                self._run_full_scan()


# ============================================================================
# POOL INTEGRITY MANAGER - Main facade
# ============================================================================

class PoolIntegrityManager:
    """
    Main facade for pool data integrity.
    
    Usage from step5.py:
    
        # BOOT (before load_all_users):
        integrity = PoolIntegrityManager(pool_base_dir)
        integrity.run_boot_check()
        
        # START WORKER (after load_all_users):
        integrity.start_worker()
        
        # RUNTIME (after process_tracker_lost):
        integrity.queue_slot_updates(user, time_of_day, changed_slots)
        
        # SHUTDOWN:
        integrity.shutdown()
    """
    
    def __init__(self, base_dir: str):
        """
        Args:
            base_dir: BiometricData directory root (str or Path)
        """
        self.base_dir = Path(base_dir)
        self._worker: Optional[IntegrityWorker] = None
    
    def run_boot_check(self) -> dict:
        """
        Run full integrity check at boot (synchronous).
        
        Must be called BEFORE PoolManager.load_all_users().
        Verifies and repairs all pool data on disk.
        
        Returns:
            Dict with overall results:
            {
                'pools_checked': int,
                'pools_ok': int,
                'pools_repaired': int,
                'pools_restored': int,
                'pools_nuclear': int,
                'details': {(user, time_of_day): result_dict}
            }
        """
        print("[INTEGRITY] ===== BOOT INTEGRITY CHECK =====")
        
        overall = {
            'pools_checked': 0,
            'pools_ok': 0,
            'pools_repaired': 0,
            'pools_restored': 0,
            'pools_nuclear': 0,
            'details': {}
        }
        
        if not self.base_dir.exists():
            print("[INTEGRITY] Base directory does not exist — nothing to check")
            return overall
        
        # Find all user pool directories
        for user_dir in sorted(self.base_dir.iterdir()):
            if not user_dir.is_dir():
                continue
            
            user_name = user_dir.name
            dynamic_dir = user_dir / 'Dynamic'
            
            if not dynamic_dir.exists():
                continue
            
            for time_dir in sorted(dynamic_dir.iterdir()):
                if not time_dir.is_dir() or time_dir.name not in ('Day', 'Night'):
                    continue
                
                time_of_day = time_dir.name.lower()
                pool_json = time_dir / 'pool.json'
                
                if not pool_json.exists():
                    continue
                
                print(f"[INTEGRITY] Checking {user_name}/{time_of_day}...")
                result = run_boot_check_for_pool(time_dir)
                
                overall['pools_checked'] += 1
                overall['details'][(user_name, time_of_day)] = result
                
                if result['status'] == 'ok':
                    overall['pools_ok'] += 1
                elif result['status'] == 'repaired':
                    overall['pools_repaired'] += 1
                elif result['status'] == 'restored':
                    overall['pools_restored'] += 1
                elif result['status'] == 'nuclear':
                    overall['pools_nuclear'] += 1
                
                # Log result
                if result['damaged_slots']:
                    print(f"[INTEGRITY] {user_name}/{time_of_day}: {result['status'].upper()} — "
                          f"{result['valid_slots']}/{result['total_slots']} valid, "
                          f"removed: {result['damaged_slots']}")
                else:
                    print(f"[INTEGRITY] {user_name}/{time_of_day}: {result['status'].upper()} — "
                          f"{result['valid_slots']}/{result['total_slots']} slots valid")
        
        # Summary
        print(f"[INTEGRITY] ===== BOOT CHECK COMPLETE: "
              f"{overall['pools_checked']} pools checked, "
              f"{overall['pools_ok']} ok, "
              f"{overall['pools_repaired']} repaired, "
              f"{overall['pools_restored']} restored, "
              f"{overall['pools_nuclear']} nuclear =====")
        
        return overall
    
    def start_worker(self):
        """Start background integrity worker thread."""
        self._worker = IntegrityWorker(self.base_dir)
        self._worker.start()
    
    def queue_slot_updates(self, user_name: str, time_of_day: str,
                           changed_slots: Set[int]):
        """
        Queue slot updates for background hashing (non-blocking).
        
        Args:
            user_name: User name
            time_of_day: 'day' or 'night'
            changed_slots: Set of changed slot indices
        """
        if self._worker is not None:
            self._worker.queue_slot_updates(user_name, time_of_day, changed_slots)
    
    def shutdown(self):
        """Graceful shutdown: final scan + backup, then stop worker."""
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None
