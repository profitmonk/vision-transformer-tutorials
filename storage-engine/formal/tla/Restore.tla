-------------------------------- MODULE Restore --------------------------------
(***************************************************************************)
(* Ledger restore protocol (restore.rs `restore`, `apply_changes`,          *)
(* `write_file`): pre-restore checkpoint, apply (removals, then temp file  *)
(* -> fsync -> rename per path), post-restore snapshot, verify; with       *)
(* crashes (SIGKILL and power loss) at every step, and repeated restores,  *)
(* snapshots and user edits in between.                                    *)
(*                                                                         *)
(* Requirements checked (REQUIREMENTS.md):                                 *)
(*   DUR-4  before a restore modifies any path, the folder's state is      *)
(*          committed; so after any crash both that state and the target   *)
(*          are restorable                                        Dur4     *)
(*   RES-4  every value a restore overwrites or removes is in a commit     *)
(*          (the restore can be undone)                           Res4     *)
(*   DUR-7  no torn file under its final name after power loss    Dur7     *)
(*   RES-1  a restore that completes without interference leaves the       *)
(*          folder equal to the target                            Res1     *)
(*                                                                         *)
(* Modelled: a folder of two paths, each absent (0) or holding content 1   *)
(* or 2; commits as the set of folder states recorded in history (their    *)
(* durability is Snapshot.tla's job); the folder's visible state (page     *)
(* cache) and durable state per path; a rename or removal stays volatile   *)
(* until written back, which the OS may do at any moment; power loss       *)
(* reverts to the durable state.  The target is any commit in history.     *)
(* Abstracted away: modes, mtimes, symlinks and directories (a type change *)
(* is a removal plus a write), parallelism of `apply_changes` (each path   *)
(* is independent, so any interleaving is covered by the arbitrary order   *)
(* below), partial restores, `.ledgerignore`.                              *)
(*                                                                         *)
(* Environment: with "ConcurrentEdits" in Flags, the user or an agent may  *)
(* write a path while a restore runs (adversary 4 of REQUIREMENTS.md §1).  *)
(*                                                                         *)
(* Bounds (Restore.cfg): 2 paths x 3 values, 2 restores, 2 snapshots,      *)
(* 2 edits, 1 crash.                                                       *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Paths, MaxRestores, MaxSnaps, MaxEdits, MaxCrashes, Flags

Has(f) == f \in Flags
Vals == {0, 1, 2}
Torn == 9   \* a torn file (content lost)
Init0 == [p \in Paths |-> 1]

VARIABLES
    folder,     \* visible content per path (or Torn)
    dfolder,    \* what survives power loss
    hist,       \* folder states recorded as commits
    head,
    pc, target, pre, todo, cur, stage,
    nRestores, nSnaps, nEdits, crashes,
    touched, lastPre, lastTarget, unrecoverable, interfered,
    dataLost    \* paths whose content was renamed in without an fsync

vars == <<folder, dfolder, hist, head, pc, target, pre, todo, cur, stage,
          nRestores, nSnaps, nEdits, crashes, touched, lastPre, lastTarget,
          unrecoverable, interfered, dataLost>>

Init ==
    /\ folder = Init0 /\ dfolder = Init0
    /\ hist = {Init0} /\ head = Init0
    /\ pc = "idle" /\ target = Init0 /\ pre = Init0 /\ todo = {} /\ cur = "none"
    /\ stage = "none"
    /\ nRestores = 0 /\ nSnaps = 0 /\ nEdits = 0 /\ crashes = 0
    /\ touched = FALSE /\ lastPre = Init0 /\ lastTarget = Init0
    /\ unrecoverable = FALSE /\ interfered = FALSE /\ dataLost = {}

\* A snapshot of the folder (commits only if it changed).  Torn files are
\* recorded as they read (that is a durability failure, flagged by Dur7).
Commit(f) == /\ hist' = hist \cup {f} /\ head' = f

Snapshot ==
    /\ pc = "idle" /\ nSnaps < MaxSnaps
    /\ nSnaps' = nSnaps + 1
    /\ Commit(folder)
    /\ UNCHANGED <<dataLost, folder, dfolder, pc, target, pre, todo, cur, stage,
                   nRestores, nEdits, crashes, touched, lastPre, lastTarget,
                   unrecoverable, interfered>>

\* A user (or agent) writes a path.  Durable at once (its own fsync is not
\* Ledger's concern).  While a restore runs only with ConcurrentEdits.
Edit ==
    /\ pc = "idle" \/ Has("ConcurrentEdits")
    /\ nEdits < MaxEdits
    /\ \E p \in Paths, v \in Vals :
        /\ folder' = [folder EXCEPT ![p] = v]
        /\ dfolder' = [dfolder EXCEPT ![p] = v]
    /\ nEdits' = nEdits + 1
    /\ interfered' = (interfered \/ pc # "idle")
    /\ UNCHANGED <<dataLost, hist, head, pc, target, pre, todo, cur, stage, nRestores,
                   nSnaps, crashes, touched, lastPre, lastTarget, unrecoverable>>

\* clear_staging, read the target, pre-restore checkpoint.
RestoreStart ==
    /\ pc = "idle" /\ nRestores < MaxRestores
    /\ \E t \in hist : target' = t
    /\ nRestores' = nRestores + 1
    /\ pre' = folder
    /\ IF Has("SkipCheckpoint") \/ Has("CheckpointAfterApply")
       THEN UNCHANGED <<hist, head>> ELSE Commit(folder)
    /\ pc' = "plan"
    /\ interfered' = FALSE
    /\ UNCHANGED <<dataLost, folder, dfolder, todo, cur, stage, nSnaps, nEdits, crashes,
                   touched, lastPre, lastTarget, unrecoverable>>

\* diff_trees(pre.tree, target)
Plan ==
    /\ pc = "plan"
    /\ todo' = {p \in Paths : pre[p] # target[p]}
    /\ lastPre' = pre /\ lastTarget' = target
    /\ pc' = IF Has("CheckpointAfterApply") THEN "apply_first" ELSE "apply"
    /\ UNCHANGED <<dataLost, folder, dfolder, hist, head, target, pre, cur, stage,
                   nRestores, nSnaps, nEdits, crashes, touched, unrecoverable,
                   interfered>>

\* Overwriting or removing what the folder holds now: it must be recorded.
Overwrite(p) ==
    /\ touched' = TRUE
    /\ unrecoverable' = (unrecoverable \/ ~\E h \in hist : h[p] = folder[p])

\* Removals (target absent) are a single unlink.
Remove ==
    /\ pc \in {"apply", "apply_first"} /\ cur = "none"
    /\ \E p \in todo :
        /\ target[p] = 0
        /\ Overwrite(p)
        /\ folder' = [folder EXCEPT ![p] = 0]
        /\ todo' = todo \ {p}
    /\ pc' = IF pc = "apply_first" THEN "late_checkpoint" ELSE pc
    /\ UNCHANGED <<dataLost, dfolder, hist, head, target, pre, cur, stage, nRestores,
                   nSnaps, nEdits, crashes, lastPre, lastTarget, interfered>>

\* write_file: create temp, write, fsync, rename.  The temp file lives in
\* .ledger/tmp, so it is invisible in the folder until the rename.
WriteBegin ==
    /\ pc \in {"apply", "apply_first"} /\ cur = "none"
    /\ \E p \in todo :
        /\ target[p] # 0
        /\ cur' = p /\ todo' = todo \ {p}
        /\ stage' = IF Has("NoFsyncBeforeRename") THEN "rename_unsynced" ELSE "rename"
    /\ UNCHANGED <<dataLost, folder, dfolder, hist, head, pc, target, pre, nRestores,
                   nSnaps, nEdits, crashes, touched, lastPre, lastTarget,
                   unrecoverable, interfered>>

\* The rename publishes the new content.  "dataLost" marks content whose
\* fsync was skipped: if the entry reaches disk before the data, the file
\* is torn.
Rename ==
    /\ cur # "none" /\ stage \in {"rename", "rename_unsynced"}
    /\ Overwrite(cur)
    /\ folder' = [folder EXCEPT ![cur] = target[cur]]
    /\ dataLost' = IF stage = "rename_unsynced" THEN dataLost \cup {cur} ELSE dataLost \ {cur}
    /\ cur' = "none" /\ stage' = "none"
    /\ pc' = IF pc = "apply_first" THEN "late_checkpoint" ELSE pc
    /\ UNCHANGED <<dfolder, hist, head, target, pre, todo, nRestores, nSnaps,
                   nEdits, crashes, lastPre, lastTarget, interfered>>

\* Mutation CheckpointAfterApply: the checkpoint is taken after the first change.
LateCheckpoint ==
    /\ pc = "late_checkpoint"
    /\ Commit(pre)
    /\ pc' = "apply"
    /\ UNCHANGED <<folder, dfolder, target, pre, todo, cur, stage, nRestores,
                   nSnaps, nEdits, crashes, touched, lastPre, lastTarget,
                   unrecoverable, interfered, dataLost>>

ApplyDone ==
    /\ pc = "apply" /\ todo = {} /\ cur = "none"
    /\ pc' = "post"
    /\ UNCHANGED <<folder, dfolder, hist, head, target, pre, todo, cur, stage,
                   nRestores, nSnaps, nEdits, crashes, touched, lastPre,
                   lastTarget, unrecoverable, interfered, dataLost>>

\* Post-restore snapshot, then verify against the target.
Post ==
    /\ pc = "post"
    /\ Commit(folder)
    /\ pc' = "verified"
    /\ UNCHANGED <<folder, dfolder, target, pre, todo, cur, stage, nRestores,
                   nSnaps, nEdits, crashes, touched, lastPre, lastTarget,
                   unrecoverable, interfered, dataLost>>

Finish ==
    /\ pc = "verified"
    /\ pc' = "idle"
    /\ UNCHANGED <<folder, dfolder, hist, head, target, pre, todo, cur, stage,
                   nRestores, nSnaps, nEdits, crashes, touched, lastPre,
                   lastTarget, unrecoverable, interfered, dataLost>>

\* The OS writes back one pending rename or unlink.
Writeback ==
    /\ \E p \in Paths :
        /\ dfolder[p] # folder[p]
        /\ dfolder' = [dfolder EXCEPT ![p] = folder[p]]
    /\ UNCHANGED <<folder, hist, head, pc, target, pre, todo, cur, stage,
                   nRestores, nSnaps, nEdits, crashes, touched, lastPre,
                   lastTarget, unrecoverable, interfered, dataLost>>

Crash ==
    /\ crashes < MaxCrashes
    /\ crashes' = crashes + 1
    /\ pc' = "idle" /\ todo' = {} /\ cur' = "none" /\ stage' = "none"
    /\ \E power \in BOOLEAN :
        IF power
        THEN \* volatile renames are lost; an entry that reached disk without
             \* its data is a torn file
             /\ folder' = [p \in Paths |-> IF p \in dataLost /\ dfolder[p] = folder[p] /\ folder[p] # 0
                                           THEN Torn ELSE dfolder[p]]
             /\ dfolder' = [p \in Paths |-> IF p \in dataLost /\ dfolder[p] = folder[p] /\ folder[p] # 0
                                            THEN Torn ELSE dfolder[p]]
             /\ dataLost' = {}
        ELSE UNCHANGED <<folder, dfolder, dataLost>>
    /\ UNCHANGED <<hist, head, target, pre, nRestores, nSnaps, nEdits, touched,
                   lastPre, lastTarget, unrecoverable, interfered>>

Next ==
    \/ Snapshot \/ Edit \/ RestoreStart \/ Plan \/ Remove \/ WriteBegin
    \/ Rename \/ LateCheckpoint \/ ApplyDone \/ Post \/ Finish
    \/ Writeback \/ Crash

Spec == Init /\ [][Next]_vars

------------------------------------------------------------------------------
Dur4 == touched => lastPre \in hist /\ lastTarget \in hist
Res4 == ~unrecoverable
Dur7 == \A p \in Paths : folder[p] # Torn
Res1 == (pc = "verified" /\ ~interfered) => \A p \in Paths : folder[p] = target[p]
=============================================================================
