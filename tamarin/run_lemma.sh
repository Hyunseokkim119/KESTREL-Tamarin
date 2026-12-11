#!/bin/bash
# Prove one lemma of kestrel.spthy with a wall-clock timeout and a heap cap and
# write the Tamarin output to logs/<lemma>.log.
#
# usage: ./run_lemma.sh <lemma> [timeout_s]
#
# Requirements: tamarin-prover and maude on PATH (tested with Tamarin 1.12.0 and
# Maude 3.5.1). If Maude cannot find its prelude, export MAUDE_LIB=<directory
# that contains prelude.maude> before calling this script.
set -u
L=$1; T=${2:-1500}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 2
export LC_ALL=C.UTF-8 LANG=C.UTF-8
mkdir -p logs
start=$(date +%s)
# one core (-N1), heap capped at 2.6 GB (-M2600m)
timeout "$T" tamarin-prover --prove="$L" kestrel.spthy +RTS -N1 -M2600m -RTS > "logs/$L.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$(( $(date +%s)-start ))s theory=kestrel.spthy" >> "logs/$L.log"
exit 0
