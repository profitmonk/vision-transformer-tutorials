------------------------------- MODULE Snapshot -------------------------------
(***************************************************************************)
(* Ledger snapshot commit protocol (repo.rs `Repo::snapshot` steps 4-5,     *)
(* store.rs `LocalBackend::{put,sync}`, meta.rs `cas_ref`).                 *)
(*                                                                         *)
(* Requirements checked (REQUIREMENTS.md):                                 *)
(*   DUR-1  every ref points to a commit whose closure is durable      Dur1 *)
(*   DUR-2  scan-cache entries reference only durable objects          Dur2 *)
(*   DUR-3  after any crash no torn object is visible, and (Dur1) the       *)
(*          previous HEAD is still complete                            Dur3 *)
(*   DUR-6  a run whose store write failed moves no ref, no cache      Dur6 *)
(*   CON-2  ref updates are compare-and-swap: no lost update           Con2 *)
(*                                                                         *)
(* Modelled:                                                               *)
(*  - Each store file (loose object or pack; "object" below) has three     *)
(*    pieces of on-disk state, each "none" | "vol" (in the page cache      *)
(*    only) | "dur" (on stable storage): its data, its directory entry,    *)
(*    and the entry of its parent directory in the store root.  Loose      *)
(*    objects live in per-prefix directories created on demand; packs and  *)
(*    commits in `packs/`.                                                 *)
(*  - `put`: create dir, write temp file, fsync temp, rename (store.rs).    *)
(*    A write may fail (ENOSPC, EIO).  `put` and `has()` skip objects that *)
(*    are already visible (dedup).                                         *)
(*  - `sync`: fsync each file put by this process, then each of their      *)
(*    directories (and, after the fix, the store root and the directories  *)
(*    of objects this process reused).                                     *)
(*  - The OS may persist any pending write at any moment, in any order     *)
(*    (action Writeback).  SIGKILL loses process state only; power loss    *)
(*    additionally loses every write that is still "vol".                  *)
(*  - The ref and the scan cache live in SQLite (WAL, synchronous=FULL):   *)
(*    each update is one atomic, durable transaction.  CAS reads and       *)
(*    writes the ref atomically (one transaction).                         *)
(*  - Any number of runs, each snapshotting an arbitrary non-empty subset  *)
(*    of the objects (so dedup against earlier, possibly crashed runs is   *)
(*    explored), optionally as a probe (commit = false, `ledger status`).  *)
(* Abstracted away: chunking, hashing, tree building (objects are opaque), *)
(* pack contents (one pack = one file whose fate its objects share), the   *)
(* event log, the file walk.  `init`'s own durability is out of scope: the *)
(* store root itself is assumed durable.                                   *)
(*                                                                         *)
(* Bounds (Snapshot.cfg): 1 process with the repository lock, 2 objects,   *)
(* 3 runs, 2 crashes of either kind.  SnapshotCon.cfg: 2 processes         *)
(* without the lock, checking Con2 only (see README).                      *)
(*                                                                         *)
(* Flags selects protocol variants (to reproduce the pre-fix code) and     *)
(* deliberate mutations (to show each property can fail); see README.      *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, Sequences, TLC

CONSTANTS Procs, Objs, MaxRuns, MaxCrashes, UseLock, Flags

CN == [i \in 1..MaxRuns |-> "c" \o ToString(i)]

Commits == {CN[i] : i \in 1..Len(CN)}
Names   == Objs \cup Commits
Dir(x)  == IF x \in Commits THEN "packs" ELSE x
Dirs    == {"packs"} \cup Objs
None    == "none"

Has(f) == f \in Flags

VARIABLES
    data, ent, dir,          \* on-disk state per file / directory
    ref, parentOf, content,  \* ref and the commits' recorded contents
    cache, cacheBy,          \* scan cache and the run that wrote it
    committed, writeFailed,  \* history variables
    runs, crashes,
    pc, run, todo, cur, stage, probe, par, unsynced, reused

vars == <<data, ent, dir, ref, parentOf, content, cache, cacheBy, committed,
          writeFailed, runs, crashes, pc, run, todo, cur, stage, probe, par,
          unsynced, reused>>
procVars == <<pc, run, todo, cur, stage, probe, par, unsynced, reused>>

Visible(x) == ent[x] # None /\ dir[Dir(x)] # None
Durable(x) == data[x] = "dur" /\ ent[x] = "dur" /\ dir[Dir(x)] = "dur"

RECURSIVE Anc(_)
Anc(c) == IF c = None THEN {} ELSE {c} \cup Anc(parentOf[c])
Closure(c) == UNION {{d} \cup content[d] : d \in Anc(c)}

\* Order of the steps after the commit object is stored (real: sync, cache, cas).
Steps == IF Has("CacheBeforeSync") THEN <<"cache", "sync", "cas">>
         ELSE IF Has("CasBeforeSync") THEN <<"cas", "sync", "cache">>
         ELSE <<"sync", "cache", "cas">>
ProbeSteps == IF Has("CacheBeforeSync") THEN <<"cache", "sync">> ELSE <<"sync", "cache">>

Init ==
    /\ data = [x \in Names |-> None]
    /\ ent = [x \in Names |-> None]
    /\ dir = [d \in Dirs |-> None]
    /\ ref = None
    /\ parentOf = [c \in Commits |-> None]
    /\ content = [c \in Commits |-> {}]
    /\ cache = {} /\ cacheBy = None
    /\ committed = {} /\ writeFailed = {}
    /\ runs = 0 /\ crashes = 0
    /\ pc = [p \in Procs |-> "idle"]
    /\ run = [p \in Procs |-> None]
    /\ todo = [p \in Procs |-> {}]
    /\ cur = [p \in Procs |-> None]
    /\ stage = [p \in Procs |-> None]
    /\ probe = [p \in Procs |-> FALSE]
    /\ par = [p \in Procs |-> None]
    /\ unsynced = [p \in Procs |-> {}]
    /\ reused = [p \in Procs |-> {}]

Busy(p) == pc[p] # "idle"

Start(p) ==
    /\ pc[p] = "idle" /\ runs < Len(CN)
    /\ UseLock => \A q \in Procs : ~Busy(q)
    /\ \E S \in (SUBSET Objs) \ {{}}, pr \in BOOLEAN :
        /\ run' = [run EXCEPT ![p] = CN[runs + 1]]
        /\ content' = [content EXCEPT ![CN[runs + 1]] = S]
        /\ todo' = [todo EXCEPT ![p] = S]
        /\ probe' = [probe EXCEPT ![p] = pr]
        /\ pc' = [pc EXCEPT ![p] = "objs"]
    /\ runs' = runs + 1
    /\ unsynced' = [unsynced EXCEPT ![p] = {}]
    /\ reused' = [reused EXCEPT ![p] = {}]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, cache, cacheBy, committed,
                   writeFailed, crashes, cur, stage, par>>

\* has() / put() found the object already visible: reuse it.
Reuse(p) ==
    /\ pc[p] \in {"objs", "cobj"} /\ cur[p] = None
    /\ \E x \in todo[p] :
        /\ Visible(x)
        /\ todo' = [todo EXCEPT ![p] = @ \ {x}]
        /\ reused' = IF Has("OrigReuse") THEN reused
                     ELSE [reused EXCEPT ![p] = @ \cup {x}]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, cache, cacheBy,
                   committed, writeFailed, runs, crashes, pc, run, cur, stage,
                   probe, par, unsynced>>

BeginPut(p) ==
    /\ pc[p] \in {"objs", "cobj"} /\ cur[p] = None
    /\ \E x \in todo[p] :
        /\ ~Visible(x)
        /\ cur' = [cur EXCEPT ![p] = x]
        /\ todo' = [todo EXCEPT ![p] = @ \ {x}]
        /\ stage' = [stage EXCEPT ![p] = "w"]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, cache, cacheBy,
                   committed, writeFailed, runs, crashes, pc, run, probe, par,
                   unsynced, reused>>

Abort(p) ==
    /\ pc' = [pc EXCEPT ![p] = "idle"]
    /\ cur' = [cur EXCEPT ![p] = None]
    /\ stage' = [stage EXCEPT ![p] = None]
    /\ todo' = [todo EXCEPT ![p] = {}]

\* create_dir_all + write the temp file.  May fail.
PutWrite(p) ==
    LET x == cur[p] IN
    /\ stage[p] = "w"
    /\ \/ /\ data' = [data EXCEPT ![x] = "vol"]
          /\ dir' = [dir EXCEPT ![Dir(x)] = IF @ = None THEN "vol" ELSE @]
          /\ stage' = [stage EXCEPT ![p] = IF Has("NoFsyncBeforeRename") THEN "r" ELSE "f"]
          /\ UNCHANGED <<writeFailed, pc, cur, todo>>
       \/ /\ writeFailed' = writeFailed \cup {run[p]}
          /\ UNCHANGED <<data, dir>>
          /\ IF Has("IgnoreWriteError")
             THEN \* the error is swallowed: the object is skipped, the run goes on
                  /\ cur' = [cur EXCEPT ![p] = None]
                  /\ stage' = [stage EXCEPT ![p] = None]
                  /\ UNCHANGED <<pc, todo>>
             ELSE Abort(p)
    /\ UNCHANGED <<ent, ref, parentOf, content, cache, cacheBy, committed, runs,
                   crashes, run, probe, par, unsynced, reused>>

PutFsync(p) ==
    /\ stage[p] = "f"
    /\ data' = [data EXCEPT ![cur[p]] = "dur"]
    /\ stage' = [stage EXCEPT ![p] = "r"]
    /\ UNCHANGED <<ent, dir, ref, parentOf, content, cache, cacheBy, committed,
                   writeFailed, runs, crashes, pc, run, todo, cur, probe, par,
                   unsynced, reused>>

PutRename(p) ==
    LET x == cur[p] IN
    /\ stage[p] = "r"
    /\ ent' = [ent EXCEPT ![x] = "vol"]
    /\ unsynced' = [unsynced EXCEPT ![p] = @ \cup {x}]
    /\ cur' = [cur EXCEPT ![p] = None]
    /\ stage' = [stage EXCEPT ![p] = None]
    /\ UNCHANGED <<data, dir, ref, parentOf, content, cache, cacheBy, committed,
                   writeFailed, runs, crashes, pc, run, todo, probe, par,
                   reused>>

\* All objects of the tree stored: read HEAD and store the commit object.
ObjsDone(p) ==
    /\ pc[p] = "objs" /\ cur[p] = None /\ todo[p] = {}
    /\ IF probe[p]
       THEN pc' = [pc EXCEPT ![p] = ProbeSteps[1]] /\ UNCHANGED <<todo, par>>
       ELSE /\ par' = [par EXCEPT ![p] = ref]
            /\ todo' = [todo EXCEPT ![p] = {run[p]}]
            /\ pc' = [pc EXCEPT ![p] = "cobj"]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, cache, cacheBy,
                   committed, writeFailed, runs, crashes, run, cur, stage,
                   probe, unsynced, reused>>

CommitStored(p) ==
    /\ pc[p] = "cobj" /\ cur[p] = None /\ todo[p] = {}
    /\ pc' = [pc EXCEPT ![p] = Steps[1]]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, cache, cacheBy,
                   committed, writeFailed, runs, crashes, run, todo, cur, stage,
                   probe, par, unsynced, reused>>

StepSeq(p) == IF probe[p] THEN ProbeSteps ELSE Steps
NextStep(p, s) ==
    LET seq == StepSeq(p)
        i == CHOOSE i \in 1..Len(seq) : seq[i] = s
    IN IF i = Len(seq) THEN "idle" ELSE seq[i + 1]

\* ObjectStore::sync = flush + LocalBackend::sync.
Sync(p) ==
    LET mine == unsynced[p] \cup reused[p]
        ds == {Dir(x) : x \in mine}
    IN
    /\ pc[p] = "sync"
    /\ \/ /\ data' = [x \in Names |-> IF x \in mine /\ data[x] = "vol" THEN "dur" ELSE data[x]]
          /\ ent' = IF Has("SkipDirSync") THEN ent
                    ELSE [x \in Names |-> IF Dir(x) \in ds /\ ent[x] = "vol" THEN "dur" ELSE ent[x]]
          /\ dir' = IF Has("OrigNoRootSync") \/ Has("SkipDirSync") THEN dir
                    ELSE [d \in Dirs |-> IF d \in ds /\ dir[d] = "vol" THEN "dur" ELSE dir[d]]
          /\ pc' = [pc EXCEPT ![p] = NextStep(p, "sync")]
          /\ unsynced' = [unsynced EXCEPT ![p] = {}]
          /\ UNCHANGED <<writeFailed>>
       \/ \* fsync failed (EIO): the snapshot fails
          /\ writeFailed' = writeFailed \cup {run[p]}
          /\ pc' = [pc EXCEPT ![p] = "idle"]
          /\ UNCHANGED <<data, ent, dir, unsynced>>
    /\ UNCHANGED <<ref, parentOf, content, cache, cacheBy, committed, runs,
                   crashes, run, todo, cur, stage, probe, par, reused>>

UpdateCache(p) ==
    /\ pc[p] = "cache"
    /\ cache' = content[run[p]]
    /\ cacheBy' = run[p]
    /\ pc' = [pc EXCEPT ![p] = NextStep(p, "cache")]
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, committed,
                   writeFailed, runs, crashes, run, todo, cur, stage, probe,
                   par, unsynced, reused>>

Cas(p) ==
    /\ pc[p] = "cas"
    /\ IF ref = par[p] \/ Has("PlainRefWrite")
       THEN /\ ref' = run[p]
            /\ parentOf' = [parentOf EXCEPT ![run[p]] = par[p]]
            /\ committed' = committed \cup {run[p]}
            /\ pc' = [pc EXCEPT ![p] = NextStep(p, "cas")]
       ELSE \* "another process updated the repository": bail
            /\ pc' = [pc EXCEPT ![p] = "idle"]
            /\ UNCHANGED <<ref, parentOf, committed>>
    /\ UNCHANGED <<data, ent, dir, content, cache, cacheBy, writeFailed, runs,
                   crashes, run, todo, cur, stage, probe, par, unsynced, reused>>

\* The OS persists one pending write (any order).
Writeback ==
    \/ \E x \in Names : data[x] = "vol" /\ data' = [data EXCEPT ![x] = "dur"] /\ UNCHANGED <<ent, dir>>
    \/ \E x \in Names : ent[x] = "vol" /\ ent' = [ent EXCEPT ![x] = "dur"] /\ UNCHANGED <<data, dir>>
    \/ \E d \in Dirs : dir[d] = "vol" /\ dir' = [dir EXCEPT ![d] = "dur"] /\ UNCHANGED <<data, ent>>

WritebackStep ==
    /\ Writeback
    /\ UNCHANGED <<ref, parentOf, content, cache, cacheBy, committed,
                   writeFailed, runs, crashes, procVars>>

ResetProcs ==
    /\ pc' = [p \in Procs |-> "idle"]
    /\ cur' = [p \in Procs |-> None]
    /\ stage' = [p \in Procs |-> None]
    /\ todo' = [p \in Procs |-> {}]
    /\ unsynced' = [p \in Procs |-> {}]
    /\ reused' = [p \in Procs |-> {}]
    /\ UNCHANGED <<run, probe, par>>

\* SIGKILL of every process: the page cache survives.
Kill ==
    /\ crashes < MaxCrashes
    /\ crashes' = crashes + 1
    /\ ResetProcs
    /\ UNCHANGED <<data, ent, dir, ref, parentOf, content, cache, cacheBy,
                   committed, writeFailed, runs>>

\* Power loss: every write still "vol" is lost.  A file whose entry survives
\* but whose data did not is torn ("lost").
PowerLoss ==
    /\ crashes < MaxCrashes
    /\ crashes' = crashes + 1
    /\ LET dir2 == [d \in Dirs |-> IF dir[d] = "dur" THEN "dur" ELSE None]
           ent2 == [x \in Names |-> IF ent[x] = "dur" /\ dir2[Dir(x)] = "dur" THEN "dur" ELSE None]
       IN /\ dir' = dir2
          /\ ent' = ent2
          /\ data' = [x \in Names |-> IF ent2[x] = None THEN None
                                      ELSE IF data[x] = "dur" THEN "dur" ELSE "lost"]
    /\ ResetProcs
    /\ UNCHANGED <<ref, parentOf, content, cache, cacheBy, committed,
                   writeFailed, runs>>

Next ==
    \/ \E p \in Procs : Start(p) \/ Reuse(p) \/ BeginPut(p) \/ PutWrite(p)
                        \/ PutFsync(p) \/ PutRename(p) \/ ObjsDone(p)
                        \/ CommitStored(p) \/ Sync(p) \/ UpdateCache(p) \/ Cas(p)
    \/ WritebackStep
    \/ Kill
    \/ PowerLoss

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
    /\ data \in [Names -> {None, "vol", "dur", "lost"}]
    /\ ent \in [Names -> {None, "vol", "dur"}]
    /\ dir \in [Dirs -> {None, "vol", "dur"}]
    /\ ref \in Commits \cup {None}

Dur1 == ref # None => \A x \in Closure(ref) : Durable(x)
Dur2 == \A x \in cache : Durable(x)
Dur3 == \A x \in Names : Visible(x) => data[x] # "lost"
Dur6 == /\ committed \cap writeFailed = {}
        /\ cacheBy \notin writeFailed
Con2 == \A c \in committed : c \in Anc(ref)
=============================================================================
