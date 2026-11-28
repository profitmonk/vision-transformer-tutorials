#!/usr/bin/env bash
# Run every TLA+ model check in formal/tla and compare with the expected
# outcome: the real protocol must pass; each mutation (and each pre-fix
# protocol variant) must produce a counterexample against the named
# invariant. See formal/README.md.
#
# Usage: formal/check.sh [--quick] [filter]
#   --quick   skip the slow full GC check (Gc.cfg, ~6 min on 4 cores)
#   filter    only run configs whose name contains this string
# Needs Java 11+. Uses $TLA2TOOLS if set, else formal/tools/tla2tools.jar,
# downloading it (pinned version and SHA-256) on first use.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
jar="${TLA2TOOLS:-$here/tools/tla2tools.jar}"
url="https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar"
sha="df7cef5d37bcca879817424c001696e07fd094d68a72690449af3045fd972469"
if [[ ! -f "$jar" ]]; then
  mkdir -p "$(dirname "$jar")"
  echo "downloading tla2tools.jar ($url)"
  curl -sSfL -o "$jar.part" "$url"
  mv "$jar.part" "$jar"
fi
if [[ -z "${TLA2TOOLS:-}" ]]; then
  echo "$sha  $jar" | sha256sum -c --quiet - || { echo "tla2tools.jar checksum mismatch" >&2; exit 2; }
fi

quick=0; filter=""
for a in "$@"; do
  case "$a" in
    --quick) quick=1 ;;
    *) filter="$a" ;;
  esac
done

# config            expected ("pass" or the invariant that must be violated)
checks=(
  "Snapshot                      pass"
  "SnapshotCon                   pass"
  "Snapshot_OrigReuse            Dur1"
  "Snapshot_OrigNoRootSync       Dur1"
  "Snapshot_NoFsyncBeforeRename  Dur3"
  "Snapshot_CacheBeforeSync      Dur2"
  "Snapshot_CasBeforeSync        Dur1"
  "Snapshot_IgnoreWriteError     Dur6"
  "Snapshot_SkipDirSync          Dur1"
  "SnapshotCon_PlainRefWrite     Con2"
  "Gc                            pass"
  "Gc_OrigCompaction             Gc1"
  "Gc_OrigCache                  Dur2Weak"
  "Gc_OrigCacheCommit            Gc1"
  "Gc_OrigDryRun                 Gc3"
  "Gc_DeleteBeforeFsync          Gc1"
  "Gc_NoGrace                    Gc4"
  "Gc_IgnoreSessions             Gc2"
  "Restore                       pass"
  "Restore_SkipCheckpoint        Dur4"
  "Restore_CheckpointAfterApply  Res4"
  "Restore_NoFsyncBeforeRename   Dur7"
  "Restore_ConcurrentEdits       Res4"
)

meta="$(mktemp -d)"
trap 'rm -rf -- "$meta"' EXIT
fail=0
cd "$here/tla"
for line in "${checks[@]}"; do
  read -r cfg expect <<<"$line"
  [[ -n "$filter" && "$cfg" != *"$filter"* ]] && continue
  [[ $quick == 1 && "$cfg" == "Gc" ]] && { echo "skip   $cfg (--quick)"; continue; }
  spec="${cfg%%_*}"; spec="${spec%Con}"
  t0=$SECONDS
  out="$(java -XX:+UseParallelGC -cp "$jar" tlc2.TLC -deadlock -noGenerateSpecTE -workers auto \
           -metadir "$meta/$cfg" -config "$cfg.cfg" "$spec.tla" 2>&1 || true)"
  dt=$((SECONDS - t0))
  states="$(grep -Eo '[0-9,]+ distinct states found' <<<"$out" | tail -1 || true)"
  if grep -q 'Model checking completed. No error has been found.' <<<"$out"; then
    got=pass
  elif v="$(grep -Eo 'Invariant [A-Za-z0-9]+ is violated' <<<"$out" | head -1)" && [[ -n "$v" ]]; then
    got="$(awk '{print $2}' <<<"$v")"
  else
    got=error
  fi
  if [[ "$got" == "$expect" ]]; then
    printf 'ok     %-30s %-9s %5ss  %s\n' "$cfg" "$got" "$dt" "$states"
  else
    printf 'FAIL   %-30s expected %s, got %s\n' "$cfg" "$expect" "$got"
    grep -E 'Error|error' <<<"$out" | head -5
    fail=1
  fi
done
exit $fail
