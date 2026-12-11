#!/bin/bash
# Prove every lemma of kestrel.spthy, one Tamarin call per lemma, and regenerate
# the LaTeX result table of the paper.   usage: ./run_all.sh [timeout_s]
# Running time on one core of a 2.3 GHz Xeon: about eight minutes in total.
set -u
T=${1:-1500}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 2

SANITY="exec_handshake exec_handshake_and_epoch exec_two_epochs exec_healing exec_pending_key_leak_defeats_healing"
HANDSHAKE="rk0_secrecy_D_pfs_kci rk0_secrecy_G_pfs_kci rk0_secrecy_hybrid_kem_broken auth_G_to_D_injective auth_D_to_G_injective"
HELPERS="eskR_secret rR_secret rootD_unique rootG_unique root_binding req_binding epochD_has_req reqD_unique epochG_unique"
RATCHET="ratchet_pcs root_knowledge_flows_forward epoch_agreement_D epoch_agreement_G"

for L in $SANITY $HANDSHAKE $HELPERS $RATCHET; do
  ./run_lemma.sh "$L" "$T"
  grep -E "^\s+$L \(" "logs/$L.log" || echo "  $L: NO RESULT"
  tail -n 1 "logs/$L.log"
done
python3 make_results.py
