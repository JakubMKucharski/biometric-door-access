# Biometric Pool Manager - Biometric Pattern Management System

## 📋 Overview

The **BiometricPoolManager** is an advanced biometric pattern management system with an adaptive point economy and multi-layer error protection.

## 🏗️ Architecture

### **Per-User Structure**
Each user has a separate structure:

```
BiometricData/
├── User_1/
│   ├── Anchors/
│   │   ├── Day/
│   │   │   ├── anchor_0.jpg
│   │   │   └── anchor_0.emb (float32[512])
│   │   └── Night/
│   │       └── anchor_0.jpg/emb
│   ├── Dynamic/
│   │   ├── Day/
│   │   │   ├── pool.json (metadata + points)
│   │   │   ├── slot_00_raw.jpg (original crop)
│   │   │   ├── slot_00_aligned.jpg (112x112)
│   │   │   ├── slot_00.emb (float32[512])
│   │   │   └── ... (25 slots total)
│   │   └── Night/
│   │       └── (25 slots)
│   └── Queue/
│       ├── Day/
│       │   ├── queue.json
│       │   ├── entry_00_raw.jpg
│       │   ├── entry_00_aligned.jpg
│       │   ├── entry_00.emb
│       │   └── ... (max 50 entries)
│       └── Night/
│           └── (max 50 entries)
│
└── User_2/
    └── (analogous)
```

### **Components**

#### **1. Anchors (Backup, Read-Only)**
- **Count:** Max 5 per user per time-of-day
- **Role:** Static backup patterns (they don't collect points)
- **Loading:** From existing `BiometricData/{user}/Anchors/Day/*.jpg` folders
- **Format:** JPG + .emb (embedding cache)

#### **2. Dynamic Pool (100k point economy)**
- **Count:** 25 slots per user per time-of-day
- **Structure:**
  - **Best Tier (Top 5):** Protected, do not pay tax
  - **Buffer Tier (Bottom 20):** Rotation zone, pay tax
- **Points:** Constant sum of 100,000 pts
- **Max cap:** 10,000 pts per pattern

#### **3. Input Queue**
- **Count:** Max 50 entries per user per time-of-day
- **Lifecycle:** Collection during the tracker's lifetime → Flush to the Dynamic Pool after the tracker disappears → Clear
- **Validation:**
  - **Contamination Protection:** Every entry must have similarity ≥ threshold to existing patterns (protection against the tracker jumping to another person)
  - **Redundancy Protection:** Every entry must have similarity ≤ 0.90 to existing patterns (avoiding duplicates)
  - **Rate Limiting:** Max 5 FPS on average in a sliding 1s window (prevents flooding)
- **Retrieval:** Random selection (not FIFO!)
- **Flush:** After the tracker disappears, entries are moved to the Dynamic Pool (as many as fit), the rest are discarded

---

## 💰 Point Economy

### **Batch Voting System**
The economy works in **batch voting** mode - votes are collected during the tracker's lifetime and processed in bulk after it disappears:

```
Real-time (during the tracker):
  - Recognition → Add to VotingBuffer (fast, non-blocking)
  - Display update (immediate feedback)
  - Queue collection (calibration-quality faces, max 5 FPS PTS-based)

Tracker lost:
  - Sample max 100 votes (random uniform)
  - Execute batch economics (Zero-Sum, max 2× Shame, Maintenance)
  - Flush Queue to Dynamic Pool
```

**Advantages:**
- ✅ Maximum data utilization (all frames in the buffer)
- ✅ Safe economy (max 100 votes, regardless of tracker length)
- ✅ Limited Shame (max 2 per tracker - prevents churn)
- ✅ Performance (no locks during recognition)
- ✅ Predictability (no devastation with long trackers)

**Limits per tracker:**
- Max 100 votes (sampled from everything collected)
- Max 2 Shame Penalties (remaining Anchor wins are skipped)
- Unlimited Zero-Sum (within the 100 votes)

### **Zero-Sum (Dynamic wins)**
```
Winner: +N pts (actual gain, capped at 10,000)
Losers: -N pts total (distributed proportionally among losers)

where N = min(24, 10,000 - current_winner_points)

Examples:
- Winner has 5000 pts → gains 24 pts → losers lose 24 pts in total
- Winner has 9990 pts → gains 10 pts → losers lose 10 pts in total
- Winner has 10000 pts (CAP) → gains 0 pts → losers lose 0 pts
```
**Trigger:** Recognized user, Dynamic pattern >= threshold

**Stability Feature:** When the winner reaches the cap (10,000 pts), further wins **do not change the point sum**.
The system stabilizes naturally - the best patterns reach the cap and stop taking points from others.
The point sum remains constant, there is no pool degradation.

### **Shame Penalty (Anchor wins)**
```
Executed max 2 times per tracker (the limit prevents churn).
Remaining Anchor wins are skipped.

1. Remove the weakest pattern from the Buffer (Bottom 20)
2. Its points → bonus for the new pattern
3. Immediately draw from the queue and insert
4. The new pattern gets points according to the mode:

Filling mode (sum < 100k):
  - Compute minimum safe points (second weakest + 500 buffer)
  - Give max(available, min_safe)
  - If min_safe > available → collect tax from the buffer
  - Guarantees the new pattern is NOT immediately the weakest

Replacement mode (sum = 100k):
  - Collect tax from the buffer payers
  - The new pattern gets: buffer_average + bonus
```
**Trigger:** Anchor >= threshold AND no Dynamic >= threshold

**Safety Features:** 
1. After a Shame, the new pattern always gets more points than the second weakest (prevents a Shame loop)
2. Max 2 Shames per tracker (prevents excessive churn when an Anchor dominates)

### **Maintenance (Replacing zeros)**
```
Filling mode (sum < 100k):
  - The new pattern gets: min(10k, 100k - sum)
  - No tax

Replacement mode (sum = 100k):
  - Buffer average = sum(buffer_20_points) / 20
  - Tax from the 19 live buffer payers
  - Rate = floor(average / 19)
  - Remainder = average % 19 (the weakest pay +1)
  - The new pattern gets: the average
```
**Trigger:** After every recognition (Zero-Sum or Shame) and during Flush

---

## 🔄 Operation Flow

### **1. Recognition Flow (Real-time)**
```python
# In face_save_worker after ArcFace inference:

embedding = arcface.infer(aligned_face)

# MATCHING (global - all users, all pools)
matched_user, score, is_anchor = pool_manager.match(
    embedding, 
    time_of_day='day'
)

if matched_user:
    # DISPLAY UPDATE (immediate)
    tracker.add_biometric_result(matched_user, score)
    
    # ADD TO VOTING BUFFER (collection for batch voting)
    pool_manager.add_voting_entry(
        tracker_id=tracker.id,
        user=matched_user,
        winner_embedding=embedding,
        score=score,
        is_anchor=is_anchor,
        time_of_day=time_of_day,
        metadata=None
    )
    
    # QUEUE (if calibration-quality)
    if check_calibration_quality(sharpness, eye_distance, is_day):
        pool_manager.add_to_queue(
            user=matched_user,
            raw_crop=image,
            aligned_face=aligned_face,
            embedding=embedding,
            metadata={...}
        )
```

**Note:** Economics are NOT processed in real-time! They are only collected into the buffer.

### **2. Matching Logic**
```python
def match(embedding, time_of_day):
    """
    Compares the embedding against ALL:
    - Users (User_1, User_2, ...)
    - Pools (Dynamic Day/Night, Anchors Day/Night)
    
    Day: Day pools only
    Night: Night pools only
    Twilight: Day + Night pools
    """
    best_score = -1.0
    best_user = None
    is_anchor = False
    
    for user in all_users:
        # Compare with Dynamic
        for slot in dynamic_pool:
            if slot.points > 0:
                score = dot(embedding, slot.embedding)
                # Update best...
        
        # Compare with Anchors
        for anchor in anchor_pool:
            score = dot(embedding, anchor.embedding)
            # Update best...
    
    return best_user if score >= threshold else None
```

### **3. Tracker Lost Flow (Batch Processing)**
```python
def process_tracker_lost(tracker_id):
    """
    Called by the on_tracker_lost callback when the tracker disappears.
    Processes all collected votes in batch.
    """
    buffer = voting_buffers.get(tracker_id)
    if not buffer:
        return 0
    
    user_name = buffer.user_name
    time_of_day = buffer.time_of_day  # 'day' or 'night'
    total_entries = len(buffer.entries)
    
    print(f"[TRACKER-LOST] {total_entries} voting entries")
    
    # STEP 1: Sample max 100 votes (random uniform)
    votes_to_process = select_voting_sample(buffer.entries, max_votes=100)
    
    print(f"[BATCH-VOTE] Processing {len(votes_to_process)} votes")
    
    # STEP 2: Execute batch economics
    with user_pool.lock:
        for entry in votes_to_process:
            if entry.is_anchor:
                # SHAME PENALTY
                user_pool.process_win(is_anchor=True, ...)
            else:
                # ZERO-SUM
                user_pool.process_win(is_anchor=False, winner_embedding=entry.winner_embedding)
    
    # STEP 3: Flush Queue to Dynamic Pool
    transferred = flush_user_queue(user_name, time_of_day)
    
    # STEP 4: Cleanup
    del voting_buffers[tracker_id]
    
    return transferred
```

**Examples:**
- Short tracker (50 frames) → 50 votes processed
- Long tracker (2500 frames) → 100 votes processed (4% sampling)
- Very long (15000 frames) → 100 votes processed (0.67% sampling)

### **4. Process Recognition (Internal - Batch)**
```python
def process_recognition(user, score, is_anchor, time_of_day, winner_embedding):
    """
    Operations only for the recognized user
    """
    with user_pool.lock:  # Per-user lock
        if is_anchor:
            # SHAME PENALTY
            bonus = dynamic.apply_shame_penalty()  # Remove the weakest
            
            if not queue.is_empty():
                entry = queue.pop_random()
                empty_slot = dynamic.find_first_zero()
                
                # Compute points according to the mode
                total_pts = dynamic.get_total_points()
                
                if total_pts < TOTAL_POINTS:
                    # FILLING - give from available + bonus
                    new_points = min(MAX_CAP, available + bonus)
                else:
                    # REPLACEMENT - collect tax, give average + bonus
                    avg = dynamic.calculate_buffer_average()
                    collect_tax_from_buffer(avg)
                    new_points = avg + bonus
                
                dynamic.replace_pattern(empty_slot, entry, new_points)
        else:
            # ZERO-SUM
            winner_idx = dynamic.find_pattern_by_embedding(winner_embedding)
            dynamic.apply_zero_sum(winner_idx, reward=24)
        
        # MAINTENANCE - replace all zeros
        dynamic.maintenance(queue)
        
        # Save state
        dynamic.save_state()
        queue.save_state()
```

### **5. Add to Queue (with double validation)**
```python
def add_to_queue(user, raw_crop, aligned_face, embedding, metadata):
    """
    Adding to the queue with double protection.
    
    1. Contamination Protection: similarity >= threshold (0.60/0.50)
    2. Redundancy Protection: similarity <= 0.90
    
    Checked for EVERY entry, regardless of queue state.
    """
    # Twilight → IGNORE (we don't add)
    if metadata['is_twilight']:
        return False
    
    # Get or create user pool
    user_pool = users.get(user)
    if not user_pool:
        user_pool = UserPool(user, base_dir, config)
        user_pool.load_from_disk()
        users[user] = user_pool
    
    # Select queue (Day or Night)
    queue = user_pool.day_queue if metadata['is_day'] else user_pool.night_queue
    time_of_day = 'day' if metadata['is_day'] else 'night'
    threshold = threshold_day if metadata['is_day'] else threshold_night
    
    with user_pool.lock:
        # Check similarity against all existing patterns
        best_score, has_patterns = check_user_similarity(user, embedding, time_of_day)
        
        # CONTAMINATION PROTECTION (always!)
        if has_patterns and best_score < threshold:
            # The embedding does not match the user's patterns
            print(f"[QUEUE-REJECT] similarity {best_score:.3f} < {threshold:.2f} (contamination)")
            return False
        
        # REDUNDANCY PROTECTION (always!)
        if has_patterns and best_score > similarity_threshold_queue:
            # The embedding is too similar to existing patterns
            print(f"[QUEUE-REJECT] similarity {best_score:.3f} > 0.90 (redundancy)")
            return False
        
        # Log queue start for the first entry
        if queue.is_empty() and has_patterns:
            print(f"[QUEUE-START] {user}/{time_of_day}: similarity={best_score:.3f}")
        
        # Add to the queue
        success = queue.add(raw_crop, aligned_face, embedding, metadata)
        if success:
            queue.save_state()
            print(f"[QUEUE] Added for {user} (queue size={queue.size()})")
        
        return success
```

---

## 📈 Tracker Lifecycle & Batch Voting

```
┌─────────────────────────────────────────────────────────────────┐
│  TRACKER LIFECYCLE - Batch Voting System                        │
│                                                                 │
│  Tracker appears                                                │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ COLLECTION (during the tracker's lifetime)              │   │
│  │                                                         │   │
│  │  Frame 1: match() → "User_1"                            │   │
│  │      ├─ Display update (immediate)                      │   │
│  │      ├─ add_voting_entry() → VotingBuffer               │   │
│  │      └─ add_to_queue() (if calib-quality)               │   │
│  │                                                         │   │
│  │  Frames 2-2500: match() → add to buffer                 │   │
│  │      ├─ VotingBuffer grows: 2, 3, ... 2500 entries      │   │
│  │      └─ Queue grows: 1, 2, ... 50 (max cap)             │   │
│  │                                                         │   │
│  │  [Log every 100 entries]                                │   │
│  │  [VOTE-BUFFER] Tracker 5 (User_1/day): 100 entries      │   │
│  │  [VOTE-BUFFER] Tracker 5 (User_1/day): 200 entries      │   │
│  │  ...                                                    │   │
│  └─────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       ▼                                                         │
│  Tracker disappears (grace period exhausted)                    │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ BATCH PROCESSING (after the tracker disappears)         │   │
│  │                                                         │   │
│  │  process_tracker_lost(tracker_id):                      │   │
│  │                                                         │   │
│  │  1. Sample voting entries                               │   │
│  │     ├─ Total: 2500 entries in buffer                    │   │
│  │     ├─ Sample: random 100 (4% uniform sampling)         │   │
│  │     └─ [BATCH-VOTE] Processing 100 votes                │   │
│  │                                                         │   │
│  │  2. Execute batch economics (with user lock)            │   │
│  │     ├─ For each sampled vote:                           │   │
│  │     │   ├─ If anchor: SHAME PENALTY                     │   │
│  │     │   └─ If dynamic: ZERO-SUM (+24/-1)                │   │
│  │     ├─ [BATCH-VOTE] 95 Dynamic wins, 5 Anchor wins      │   │
│  │     └─ Winner: max +2400 pts (100 wins × 24)            │   │
│  │         Losers: max -100 pts each (100 votes)           │   │
│  │                                                         │   │
│  │  3. Flush Queue to Dynamic Pool                         │   │
│  │     ├─ maintenance() - fills slots with 0 pts           │   │
│  │     │   ├─ FILLING: new slot ← 10000 pts                │   │
│  │     │   └─ REPLACEMENT: tax → new slot ← average        │   │
│  │     ├─ Ends when: no slots with 0 or the Queue is empty │   │
│  │     ├─ [FLUSH] Completed: 25 transferred                │   │
│  │     └─ queue.clear() - removes remaining entries        │   │
│  │                                                         │   │
│  │  4. Cleanup                                             │   │
│  │     └─ del voting_buffers[tracker_id]                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       ▼                                                         │
│  VotingBuffer removed, Queue empty, ready for a new tracker     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

### **6. Flush Queue (after the tracker disappears)**
```python
def flush_user_queue(user, time_of_day):
    """
    Called by the on_tracker_lost callback when the tracker disappears.
    Moves entries from the Queue to the Dynamic Pool, then clears the Queue.
    """
    with user_pool.lock:
        queue_size = queue.size()
        print(f"[FLUSH] Starting: {queue_size} entries in queue")
        
        # Use maintenance() which has the correct tax logic
        transferred = dynamic.maintenance(queue)
        
        # Clear the rest (didn't fit - no slots with 0 pts)
        remaining = queue.size()
        if remaining > 0:
            print(f"[FLUSH] Discarding {remaining} entries (no empty slots)")
        
        queue.clear()
        
        print(f"[FLUSH] Completed: {transferred} transferred to Dynamic Pool")
        return transferred
```

### **6. Tracker Lost Callback**
```python
def _on_tracker_lost(tracker):
    """
    Callback invoked by MultiFaceManager when the tracker disappears.
    """
    user = tracker.biometric_current_user
    if user is None:
        return  # Unrecognized tracker
    
    day_night = tracker.series_day_night or 'day'
    if day_night == 'twilight':
        day_night = 'day'
    
    print(f"[TRACKER-{tracker.tracker_id}] Flushing queue for {user}/{day_night}")
    
    transferred = pool_manager.flush_user_queue(user, day_night)
```

---

## 🔄 Queue Lifecycle

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRACKER LIFECYCLE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Tracker appears                                                │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ COLLECTION (during the tracker's lifetime)              │   │
│  │                                                         │   │
│  │  Frame 1: match() → "User_1"                            │   │
│  │      └─ add_to_queue():                                 │   │
│  │          ├─ Queue empty → check_user_similarity()       │   │
│  │          ├─ similarity OK → [QUEUE-START]               │   │
│  │          └─ Add entry #1                                │   │
│  │                                                         │   │
│  │  Frames 2-50: add_to_queue()                            │   │
│  │      └─ Queue grows: 2, 3, ... 50 entries               │   │
│  │                                                         │   │
│  │  Frame 51+: Queue full (max 50)                         │   │
│  │      └─ New entries rejected                            │   │
│  │                                                         │   │
│  │  [In parallel] SHAME/Zero-Sum draw from the Queue       │   │
│  │      └─ The Queue may empty during the tracker's life   │   │
│  └─────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       ▼                                                         │
│  Tracker disappears (grace period exhausted)                    │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ FLUSH (after the tracker disappears)                    │   │
│  │                                                         │   │
│  │  _on_tracker_lost(tracker):                             │   │
│  │      └─ flush_user_queue("User_1", "day"):              │   │
│  │          ├─ maintenance() - fills slots with 0 pts      │   │
│  │          │   ├─ FILLING: new slot ← 10000 pts           │   │
│  │          │   └─ REPLACEMENT: tax → new slot ← average   │   │
│  │          ├─ Ends when: no slots with 0 or Queue empty   │   │
│  │          └─ queue.clear() - removes remaining entries   │   │
│  └─────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       ▼                                                         │
│  Queue empty, ready for the next tracker                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Configuration (config.yaml)

```yaml
biometric_pool:
  enabled: true
  base_dir: "BiometricData"
  
  # Dynamic Pool
  dynamic_pool_size: 25
  best_tier_size: 5
  total_points: 100000
  max_points_per_pattern: 10000
  
  # Queue
  queue_size: 50
  
  # Economics
  win_reward: 24
  
  # Queue Similarity Threshold
  # Prevents adding crops too similar to existing patterns
  # If similarity to ANY existing pattern > this threshold, reject queue entry
  similarity_threshold_queue: 0.90
  
  # Batch Voting Configuration
  # Collects voting entries during tracker lifetime, processes in batch on tracker lost
  batch_voting:
    enabled: true
    max_votes_per_tracker: 100        # Maximum votes to process per tracker
    max_shame_per_tracker: 2          # Maximum Shame penalties per tracker (prevents churn)
    sampling_strategy: 'random_uniform'  # Sampling method: 'random_uniform'
  
  # Calibration quality (for add_to_queue)
  day:
    laplacian_threshold: 120
    min_landmark_confidence: 0.7
    max_clipping_percent: 5.0
  
  night:
    laplacian_threshold: 90
    min_landmark_confidence: 0.7
    max_clipping_percent: 15.0
  
  max_yaw_deg: 7.0
  max_pitch_deg: 10.0
```

---

## 🧵 Thread Safety

### **Concurrent Recognition**
```python
# Scenario: 2 faces at the same time
Tracker 1 recognizes User_1  → users['User_1'].lock acquired
Tracker 2 recognizes User_2  → users['User_2'].lock acquired
# Parallel execution, no blocking
```

### **Locks**
- **Global Lock:** Only for creating new users
- **Per-User Lock:** All economic operations (Zero-Sum, Shame, Maintenance, Flush)
- **Read-Only:** Matching requires no locks (embeddings are immutable)

---

## 📊 Diagnostics

### **Get Stats**
```python
stats = pool_manager.get_stats()

# Returns:
{
    'total_users': 2,
    'users': {
        'User_1': {
            'day_dynamic_points': 100000,
            'night_dynamic_points': 100000,
            'day_anchors': 3,
            'night_anchors': 2,
            'day_queue': 12,
            'night_queue': 8
        },
        'User_2': {...}
    }
}
```

### **Console Output**
```
[POOL] Loaded 2 users
[VOTE-BUFFER] Tracker 5 (User_1/day): 100 entries
[VOTE-BUFFER] Tracker 5 (User_1/day): 200 entries
[VOTE-BUFFER] Tracker 5 (User_1/day): 300 entries
[TRACKER-LOST] Tracker 5 (User_1/day): 350 entries, 14.2s duration
[BATCH-VOTE] Processing 100 votes (sampled from 350)
[ZERO-SUM] Slot 3 +24 pts
[ZERO-SUM] Slot 3 +24 pts
[SHAME] Removed slot 18 (234 pts)
[SHAME] Filling + Tax: slot 18 <- 1500 pts (available=234, min_safe=1500, tax=1266)
[ZERO-SUM] Slot 8 +24 pts
[SHAME] Removed slot 12 (456 pts)
[SHAME] Filling: slot 12 <- 2000 pts (available=2000, min_safe=1600)
[BATCH-VOTE] User_1/day: 93 Dynamic wins, 2 Shame applied, 5 Shame skipped (limit reached)
[FLUSH] Starting flush for User_1/day: 33 entries in queue
[MAINTENANCE] Replacement: slot 14 <- 4500 pts (tax from 19 payers)
[MAINTENANCE] Replaced 2 zeros
[FLUSH] Completed: 25 patterns transferred from queue to Dynamic Pool
[QUEUE] Cleared: Day
[QUEUE-START] User_2/day: new series, similarity=0.850
[QUEUE] Added for User_2 (Day, queue size=1)
[QUEUE-REJECT] User_1/day: similarity 0.350 < 0.60 (tracker contamination protection)
[QUEUE-REJECT] User_2/day: similarity 0.925 > 0.90 (too similar to existing pattern)
```

---

## ⚠️ Important Notes

### **1. Twilight Handling**
- **Matching:** Compares against Day + Night pools
- **Queue:** Does NOT add to any queue (unstable state)
- **Economics:** Uses the time_of_day from sun_time (not 'twilight')

### **2. Unknown Faces**
- Not added to any queue
- Not recognized (score < threshold)
- The system only works on recognized faces

### **3. Queue Lifecycle**
- **Max 50 entries** per user per time-of-day
- **Rate Limiting:** Max 5 FPS on average in a sliding 1s window
- **Collection:** During the tracker's lifetime (calibration-quality faces)
- **Validation (for EVERY entry):**
  - **Contamination:** similarity ≥ threshold (0.60/0.50) - must match the user
  - **Redundancy:** similarity ≤ 0.90 - must not be a duplicate
  - **Rate Limit:** average ≤ 5 FPS in a 1s window - prevents flooding
- **Flush:** After the tracker disappears → moves to the Dynamic Pool → clears the Queue
- **Discarding:** Entries that didn't fit (no slots with 0 pts) are removed

### **4. Validation & Protection**
The system applies double validation when adding to the Queue:

**A. Contamination Protection**
- Every embedding must have similarity ≥ threshold to the user's existing patterns
- Checked for **every entry**, regardless of queue state
- If similarity < threshold → the entry is rejected with a `[QUEUE-REJECT] ... (contamination)` log
- Protects against pattern contamination when the tracker "jumps" to another person

**B. Redundancy Protection**  
- Every embedding must have similarity ≤ 0.90 to existing patterns
- Prevents adding nearly identical photos
- If similarity > 0.90 → the entry is rejected with a `[QUEUE-REJECT] ... (redundancy)` log
- Maximizes diversity in the Queue

**C. Rate Limiting (PTS-based)**
- Sliding window: 1 second (based on the frame's PTS, not wall-clock)
- Max rate: 5 entries/second (average)
- Computation: uses `timestamp_ns` from the frame metadata
- If `current_fps >= 5.0` → the entry is rejected (silent)
- Prevents Queue flooding during long trackers
- Automatic cleanup of old timestamps (outside the PTS window)
- Immune to system clock changes or processing delays

**PTS-based example:**
```
Frame 1: PTS=10.0s → add (fps=0)
Frame 2: PTS=10.2s → add (fps=5.0)  [5 frames in 1s]
Frame 3: PTS=10.4s → add (fps=5.0)
Frame 4: PTS=10.6s → SKIP (fps=5.0, limit reached)
Frame 5: PTS=11.1s → add (fps=4.5)  [Frame 1 left the window]
```

**Acceptance range:** `threshold ≤ similarity ≤ 0.90` AND `fps < 5.0`
- Day: `0.60 ≤ similarity ≤ 0.90` AND rate limited
- Night: `0.50 ≤ similarity ≤ 0.90` AND rate limited

### **5. Shame Loop Protection**
The system prevents the Anchor → Shame → Anchor loop on the same slot:

**Problem without protection:**
```
1. Anchor wins (0.96 similarity)
2. Shame: remove the weakest (slot 16, 1000 pts)
3. Add a new one from the Queue (slot 16, 1000 pts)
4. The new pattern has only 1000 pts → STILL the weakest
5. The Anchor wins again (the new pattern has 0.70 < Anchor 0.96)
6. Shame: remove slot 16 → LOOP!
```

**Solution:**
- Filling mode: The new pattern gets `max(available, second_weakest + 500)`
- If more than available is needed → collect tax from the buffer
- Guarantees the new pattern is NOT immediately the weakest
- The point sum is always = 100k (through dynamic taxation)

**Example:**
```
Slots: [5000, 4800, 4500, ..., 1200, 1000]  (slot 16 the weakest)
Second weakest: 1200 pts
Min safe: 1200 + 500 = 1700 pts

Shame:
  - Remove slot 16 (1000 pts)
  - Available = 1000 pts (from the freed bonus)
  - Min safe = 1700 pts > available
  - Collect tax = 700 pts from the buffer
  - New slot 16 = 1700 pts (NOT the weakest!)
```

### **5. Cold Start**
- The system starts with anchors (backup)
- The Dynamic Pool is empty → Filling mode
- The first 10 patterns get the max cap (10k pts)
- Then it automatically switches to Replacement mode

### **6. Data Persistence**
- `pool.json` - metadata + points
- `queue.json` - list of entries
- `.emb` - embedding cache (we don't recompute)
- Auto-save after every economic operation

---

## 📦 Files

- `biometric_pool_manager.py` - The main system (~1500 lines)
- `step5.py` - The integrated pipeline with the on_tracker_lost callback
- `config.yaml` - The `biometric_pool` section
- `arcface_inference.py` - The ArcFace inference module

---

## ✅ Status

The system is fully functional with the following safeguards:
- **Thread Safety:** Per-user locks for parallel operations
- **Contamination Protection:** Validation of every entry before adding to the Queue
- **Redundancy Protection:** Duplicate avoidance (similarity > 0.90)
- **Adaptive Economics:** Automatic point economy with Zero-Sum and Shame Penalty
