---------------------------------- MODULE Gc ----------------------------------
(***************************************************************************)
(* Ledger garbage collection, pack compaction and the retention horizon    *)
(* (gc.rs `gc`, `mark`, `choose_horizon`; store.rs `repack`, `delete_pack`, *)
(* `flush_locked`), interleaved with snapshots (incl. `ledger status`       *)
(* probes), sessions, the passage of time, and crashes.                    *)
(*                                                                         *)
(* Requirements checked (REQUIREMENTS.md):                                 *)
(*   DUR-5 / GC-1  every object in the closure of a retained commit is     *)
(*                 durably stored, at every instant, across crashes  Gc1   *)
(*   DUR-2         every scan-cache entry's closure is durable       Dur2  *)
(*   GC-2          retention keeps the newest commit, every commit newer   *)
(*                 than keep_days and the start of every open session Gc2  *)
(*   GC-3          a dry run leaves no lasting change to the horizon  Gc3  *)
(*   GC-4          nothing younger than the grace period is deleted   Gc4  *)
(*                                                                         *)
(* Modelled:                                                               *)
(*  - Objects: two manifests ma, mb, each with one chunk (ca, cb), and one *)
(*    commit object per snapshot.  Chunks are loose files; manifests and   *)
(*    commits go through the in-memory pending pack, flushed as one pack   *)
(*    at sync.  Packs are content-addressed: a pack is identified by the   *)
(*    set of objects it holds, so writing a pack that already exists is a  *)
(*    no-op (store.rs `put` returns false).  (The real key hashes the      *)
(*    bytes, which also depend on entry order; compaction writes entries   *)
(*    in index order, so re-compacting a compacted pack reproduces it      *)
(*    byte for byte.  Identifying packs by their set over-approximates     *)
(*    collisions.)                                                         *)
(*  - Files are "vol" until a sync, then "dur"; power loss drops "vol"     *)
(*    files and the pending pack.  The fine-grained fsync protocol is      *)
(*    verified in Snapshot.tla; here sync makes every visible file         *)
(*    durable.  Deletions are immediate (a deletion lost to power loss     *)
(*    only resurrects garbage).                                            *)
(*  - Time: Tick ages every file present now past the grace period, and    *)
(*    moves the keep_days cutoff forward over any prefix of the history.   *)
(*  - Retention exactly as choose_horizon with keep_min = 1; keep_days is  *)
(*    chosen per GC run (None or Some).  One session, open until ended.    *)
(*  - Compaction: the live-share threshold is abstracted as a free choice: *)
(*    any old pack with at least one live entry may be compacted.          *)
(*  - The scan cache: snapshots reuse a cached manifest if it is present   *)
(*    (repo.rs `process_file` checks `has(manifest)` only).  Which         *)
(*    entries match the folder's stat is abstracted as: any cached         *)
(*    manifest the new snapshot contains.                                  *)
(*  - Meta updates (ref CAS, horizon, cache, sessions) are atomic and      *)
(*    durable (SQLite, synchronous=FULL).  One process at a time (lock).   *)
(* Abstracted away: delta bases and outboards (their liveness follows the  *)
(* same mark rule as chunks), trees, multiple refs, merge commits.         *)
(*                                                                         *)
(* Bounds (Gc.cfg): 3 snapshots, 2 GC runs, 1 crash, 2 ticks, 1 session.   *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, Sequences, TLC

CONSTANTS MaxSnaps, MaxGcs, MaxCrashes, MaxTicks, Flags

Has(f) == f \in Flags
Mans    == {"ma", "mb"}
Chunks  == {"ca", "cb"}
ChunkOf == [m \in Mans |-> IF m = "ma" THEN "ca" ELSE "cb"]
K(i)    == "k" \o ToString(i)
Idx     == 1..MaxSnaps
PackObjs == Mans \cup {K(i) : i \in Idx}

VARIABLES
    loose, looseOld,       \* chunk files
    packs,                 \* set of [objs, st, old]
    pending,               \* in-memory pack builder
    ref, horizon, parentOf, content, cache, sess, approved,   \* metadata
    recentFrom,            \* commits with index >= recentFrom are within keep_days
    pc, snapF, snapProbe, nSnaps, nGcs, crashes, ticks,
    gcDry, gcLive, gcSaved, toDelete, deletedYoung

vars == <<loose, looseOld, packs, pending, ref, horizon, parentOf, content,
          cache, sess, approved, recentFrom, pc, snapF, snapProbe, nSnaps,
          nGcs, crashes, ticks, gcDry, gcLive, gcSaved, toDelete, deletedYoung>>

InPack(o) == \E p \in packs : o \in p.objs
Present(o) == IF o \in Chunks THEN loose[o] # "none" ELSE InPack(o)
HasObj(o) == Present(o) \/ o \in pending
Durable(o) == IF o \in Chunks THEN loose[o] = "dur"
              ELSE \E p \in packs : o \in p.objs /\ p.st = "dur"

RECURSIVE ChainFrom(_, _)
ChainFrom(c, h) == IF c = 0 THEN {} ELSE IF c = h THEN {c} ELSE {c} \cup ChainFrom(parentOf[c], h)
Retained == ChainFrom(ref, horizon)
ClosureOf(cs) == UNION {{K(c)} \cup content[c] \cup {ChunkOf[m] : m \in content[c]} : c \in cs}
Live == ClosureOf(Retained)

\* choose_horizon with keep_min = 1.  0 = nothing to prune.
NewHorizon(keepDays) ==
    LET chain == Retained
        must == {ref} \cup {c \in chain : c >= recentFrom}
                      \cup (IF sess.open /\ sess.start \in chain /\ ~Has("IgnoreSessions")
                            THEN {sess.start} ELSE {})
        keep == CHOOSE c \in must : \A d \in must : c <= d
        oldest == CHOOSE c \in chain : \A d \in chain : c <= d
    IN IF ~keepDays \/ ref = 0 \/ keep = oldest THEN 0 ELSE keep

Init ==
    /\ loose = [c \in Chunks |-> "none"] /\ looseOld = [c \in Chunks |-> FALSE]
    /\ packs = {} /\ pending = {}
    /\ ref = 0 /\ horizon = 0
    /\ parentOf = [i \in Idx |-> 0] /\ content = [i \in Idx |-> {}]
    /\ cache = {} /\ sess = [start |-> 0, open |-> FALSE] /\ approved = {}
    /\ recentFrom = 1
    /\ pc = "idle" /\ snapF = {} /\ snapProbe = FALSE
    /\ nSnaps = 0 /\ nGcs = 0 /\ crashes = 0 /\ ticks = 0
    /\ gcDry = FALSE /\ gcLive = {} /\ gcSaved = 0 /\ toDelete = {}
    /\ deletedYoung = FALSE

\* Flush the pending pack and make every visible file durable.
SyncStore ==
    /\ loose' = [c \in Chunks |-> IF loose[c] = "vol" THEN "dur" ELSE loose[c]]
    /\ packs' = LET synced == {[p EXCEPT !.st = "dur"] : p \in packs}
                IN IF pending = {} \/ \E p \in packs : p.objs = pending
                   THEN synced          \* same key: put is a no-op
                   ELSE synced \cup {[objs |-> pending, st |-> "dur", old |-> FALSE]}
    /\ pending' = {}

meta == <<ref, horizon, parentOf, content, cache, sess, approved>>
counters == <<nSnaps, nGcs, crashes, ticks>>
gcv == <<gcDry, gcLive, gcSaved, toDelete>>

------------------------------------------------------------------------------
\* Snapshot (repo.rs Repo::snapshot), probe = `ledger status`.
SnapStart ==
    /\ pc = "idle" /\ nSnaps < MaxSnaps
    /\ \E F \in SUBSET Mans, pr \in BOOLEAN :
        snapF' = F /\ snapProbe' = pr
    /\ nSnaps' = nSnaps + 1
    /\ pc' = "s_objs"
    /\ UNCHANGED <<loose, looseOld, packs, pending, meta, recentFrom, nGcs,
                   crashes, ticks, gcv, deletedYoung>>

\* Hash files: cached manifests that are present are reused as is; otherwise
\* the chunk is stored unless present, and the manifest is stored unless present.
SnapObjs ==
    /\ pc = "s_objs"
    /\ LET hit(m) == m \in cache /\ HasObj(m)
           miss == {m \in snapF : ~hit(m)}
           newChunks == {ChunkOf[m] : m \in miss} \ {c \in Chunks : HasObj(c)}
       IN /\ loose' = [c \in Chunks |-> IF c \in newChunks THEN "vol" ELSE loose[c]]
          /\ looseOld' = [c \in Chunks |-> IF c \in newChunks THEN FALSE ELSE looseOld[c]]
          /\ pending' = pending \cup {m \in miss : ~HasObj(m)}
    /\ pc' = IF snapProbe THEN "s_sync" ELSE "s_commit"
    /\ UNCHANGED <<packs, meta, recentFrom, snapF, snapProbe, counters, gcv, deletedYoung>>

SnapCommit ==
    /\ pc = "s_commit"
    /\ pending' = pending \cup {K(nSnaps)}
    /\ content' = [content EXCEPT ![nSnaps] = snapF]
    /\ parentOf' = [parentOf EXCEPT ![nSnaps] = ref]
    /\ pc' = "s_sync"
    /\ UNCHANGED <<loose, looseOld, packs, ref, horizon, cache, sess, approved,
                   recentFrom, snapF, snapProbe, counters, gcv, deletedYoung>>

SnapSync ==
    /\ pc = "s_sync"
    /\ SyncStore
    /\ pc' = "s_cache"
    /\ UNCHANGED <<looseOld, meta, recentFrom, snapF, snapProbe, counters, gcv, deletedYoung>>

SnapCache ==
    /\ pc = "s_cache"
    /\ cache' = snapF
    /\ pc' = IF snapProbe THEN "idle" ELSE "s_cas"
    /\ UNCHANGED <<loose, looseOld, packs, pending, ref, horizon, parentOf,
                   content, sess, approved, recentFrom, snapF, snapProbe,
                   counters, gcv, deletedYoung>>

SnapCas ==
    /\ pc = "s_cas"
    /\ ref' = nSnaps
    /\ pc' = "idle"
    /\ UNCHANGED <<loose, looseOld, packs, pending, horizon, parentOf, content,
                   cache, sess, approved, recentFrom, snapF, snapProbe,
                   counters, gcv, deletedYoung>>

\* `ledger run`: the session's start commit is the current HEAD.
SessionStart ==
    /\ pc = "idle" /\ ref # 0 /\ sess.start = 0
    /\ sess' = [start |-> ref, open |-> TRUE]
    /\ UNCHANGED <<loose, looseOld, packs, pending, ref, horizon, parentOf,
                   content, cache, approved, recentFrom, pc, snapF, snapProbe,
                   counters, gcv, deletedYoung>>

SessionEnd ==
    /\ pc = "idle" /\ sess.open
    /\ sess' = [sess EXCEPT !.open = FALSE]
    /\ UNCHANGED <<loose, looseOld, packs, pending, ref, horizon, parentOf,
                   content, cache, approved, recentFrom, pc, snapF, snapProbe,
                   counters, gcv, deletedYoung>>

------------------------------------------------------------------------------
\* GC (gc.rs gc).
GcStart ==
    /\ pc = "idle" /\ nGcs < MaxGcs
    /\ \E dry \in BOOLEAN : gcDry' = dry
    /\ nGcs' = nGcs + 1
    /\ SyncStore
    /\ pc' = "g_ret"
    /\ UNCHANGED <<looseOld, meta, recentFrom, snapF, snapProbe, nSnaps,
                   crashes, ticks, gcLive, gcSaved, toDelete, deletedYoung>>

\* 1. Retention.  The current code evaluates a dry run by writing the
\*    proposed horizon and restoring the old one after marking (OrigDryRun).
GcRetention ==
    /\ pc = "g_ret"
    /\ \E keepDays \in BOOLEAN :
        LET h == NewHorizon(keepDays) IN
        /\ gcSaved' = horizon
        /\ IF h = 0 THEN UNCHANGED <<horizon, approved>>
           ELSE IF ~gcDry
                THEN horizon' = h /\ approved' = approved \cup {h}
                ELSE IF Has("OrigDryRun")
                     THEN horizon' = h /\ UNCHANGED approved
                     ELSE UNCHANGED <<horizon, approved>>
        \* (fixed dry run: mark is evaluated against h without storing it)
        /\ gcLive' = IF h = 0 THEN Live ELSE ClosureOf(ChainFrom(ref, h))
    /\ pc' = "g_mark"
    /\ UNCHANGED <<loose, looseOld, packs, pending, ref, parentOf, content,
                   cache, sess, recentFrom, snapF, snapProbe, counters,
                   gcDry, toDelete, deletedYoung>>

\* 2. Mark (computed above; fails if a retained object is unreadable), put a
\*    dry run's horizon back, expire sessions whose start was pruned.
GcMark ==
    /\ pc = "g_mark"
    /\ IF \E o \in gcLive : ~Present(o)
       THEN /\ pc' = "idle"
            /\ horizon' = IF gcDry THEN gcSaved ELSE horizon
            /\ UNCHANGED <<sess, cache>>
       ELSE /\ horizon' = IF gcDry THEN gcSaved ELSE horizon
            /\ sess' = IF ~gcDry /\ sess.open /\ K(sess.start) \notin gcLive
                       THEN [sess EXCEPT !.open = FALSE] ELSE sess
            \* Fix: drop scan-cache entries GC is about to make unsafe.
            /\ cache' = IF gcDry \/ Has("OrigCache") THEN cache ELSE cache \cap gcLive
            /\ pc' = IF gcDry THEN "idle" ELSE "g_loose"
    /\ UNCHANGED <<loose, looseOld, packs, pending, ref, parentOf, content,
                   approved, recentFrom, snapF, snapProbe, counters, gcv,
                   deletedYoung>>

Deletable(c) == loose[c] # "none" /\ c \notin gcLive /\ (looseOld[c] \/ Has("NoGrace"))

\* 3a. Delete unmarked loose objects older than the grace period.
GcDeleteLoose ==
    /\ pc = "g_loose"
    /\ \E c \in Chunks :
        /\ Deletable(c)
        /\ loose' = [loose EXCEPT ![c] = "none"]
        /\ deletedYoung' = (deletedYoung \/ ~looseOld[c])
    /\ UNCHANGED <<looseOld, packs, pending, meta, recentFrom, pc, snapF,
                   snapProbe, counters, gcv>>

\* 3c. Choose packs to delete (no live entry) and to compact (live share
\*     below the threshold: abstracted as a free choice).  The fix only
\*     compacts a pack that holds garbage.
GcPlanPacks ==
    /\ pc = "g_loose" /\ \A c \in Chunks : ~Deletable(c)
    /\ LET old == {p \in packs : p.old \/ Has("NoGrace")}
           empty == {p \in old : p.objs \cap gcLive = {}}
           compactable == {p \in old \ empty : Has("OrigCompaction") \/ ~(p.objs \subseteq gcLive)}
       IN \E C \in SUBSET compactable :
            /\ pending' = pending \cup UNION {p.objs \cap gcLive : p \in C}
            /\ toDelete' = {p.objs : p \in empty \cup C}
    /\ pc' = IF Has("DeleteBeforeFsync") THEN "g_flush" ELSE "g_sync"
    /\ UNCHANGED <<loose, looseOld, packs, meta, recentFrom, snapF, snapProbe,
                   counters, gcDry, gcLive, gcSaved, deletedYoung>>

\* The compacted copies must be durable before any old pack goes away.
GcSync ==
    /\ pc = "g_sync"
    /\ SyncStore
    /\ pc' = IF Has("DeleteBeforeFsync") THEN "idle" ELSE "g_del"
    /\ UNCHANGED <<looseOld, meta, recentFrom, snapF, snapProbe, counters,
                   gcv, deletedYoung>>

\* Mutation DeleteBeforeFsync only: the new pack is written (and indexed) but
\* not fsynced before the old packs are deleted; the fsync comes last.
GcFlush ==
    /\ pc = "g_flush"
    /\ packs' = IF pending = {} \/ \E p \in packs : p.objs = pending THEN packs
                ELSE packs \cup {[objs |-> pending, st |-> "vol", old |-> FALSE]}
    /\ pending' = {}
    /\ pc' = "g_del"
    /\ UNCHANGED <<loose, looseOld, meta, recentFrom, snapF, snapProbe,
                   counters, gcv, deletedYoung>>

\* Fix: never delete a pack that holds the only stored copy of a live object.
OnlyCopy(s) == \E o \in s \cap gcLive : ~\E p \in packs : p.objs # s /\ o \in p.objs

GcDeletePack ==
    /\ pc = "g_del"
    /\ \E s \in toDelete :
        /\ toDelete' = toDelete \ {s}
        /\ IF OnlyCopy(s) /\ ~Has("OrigCompaction")
           THEN UNCHANGED <<packs, deletedYoung>>
           ELSE /\ packs' = {p \in packs : p.objs # s}
                /\ deletedYoung' = (deletedYoung \/ \E p \in packs : p.objs = s /\ ~p.old)
    /\ UNCHANGED <<loose, looseOld, pending, meta, recentFrom, pc, snapF,
                   snapProbe, counters, gcDry, gcLive, gcSaved>>

GcDone ==
    /\ pc = "g_del" /\ toDelete = {}
    /\ pc' = IF Has("DeleteBeforeFsync") THEN "g_sync" ELSE "idle"
    /\ UNCHANGED <<loose, looseOld, packs, pending, meta, recentFrom, snapF,
                   snapProbe, counters, gcv, deletedYoung>>

------------------------------------------------------------------------------
Tick ==
    /\ pc = "idle" /\ ticks < MaxTicks
    /\ ticks' = ticks + 1
    /\ looseOld' = [c \in Chunks |-> loose[c] # "none" \/ looseOld[c]]
    /\ packs' = {[p EXCEPT !.old = TRUE] : p \in packs}
    /\ \E r \in recentFrom..(nSnaps + 1) : recentFrom' = r
    /\ UNCHANGED <<loose, pending, meta, pc, snapF, snapProbe, nSnaps, nGcs,
                   crashes, gcv, deletedYoung>>

Crash ==
    /\ crashes < MaxCrashes
    /\ crashes' = crashes + 1
    /\ pc' = "idle" /\ pending' = {} /\ toDelete' = {}
    /\ \E power \in BOOLEAN :
        IF power
        THEN /\ loose' = [c \in Chunks |-> IF loose[c] = "dur" THEN "dur" ELSE "none"]
             /\ packs' = {p \in packs : p.st = "dur"}
        ELSE UNCHANGED <<loose, packs>>
    /\ UNCHANGED <<looseOld, meta, recentFrom, snapF, snapProbe, nSnaps, nGcs,
                   ticks, gcDry, gcLive, gcSaved, deletedYoung>>

Next ==
    \/ SnapStart \/ SnapObjs \/ SnapCommit \/ SnapSync \/ SnapCache \/ SnapCas
    \/ SessionStart \/ SessionEnd
    \/ GcStart \/ GcRetention \/ GcMark \/ GcDeleteLoose \/ GcPlanPacks
    \/ GcSync \/ GcFlush \/ GcDeletePack \/ GcDone
    \/ Tick \/ Crash

Spec == Init /\ [][Next]_vars

------------------------------------------------------------------------------
Gc1 == \A o \in Live : Durable(o)
Dur2 == \A m \in cache : Durable(m) /\ Durable(ChunkOf[m])
\* What the pre-fix code relies on: a cached manifest that is still present
\* has its chunk (it is reused without checking).
Dur2Weak == \A m \in cache : Present(m) => Durable(m) /\ Durable(ChunkOf[m])
Gc2 == /\ ref # 0 => ref \in Retained
       /\ \A c \in Idx : (c <= ref /\ c >= recentFrom /\ c \in ChainFrom(ref, 0)) => c \in Retained
       /\ sess.open => sess.start \in Retained
Gc3 == horizon = 0 \/ horizon \in approved
Gc4 == ~deletedYoung
=============================================================================
