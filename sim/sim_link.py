#!/usr/bin/env python3
"""
sim_link.py -- message sizes, airtime and Monte-Carlo completion times for the
KESTREL handshake and ratchet epoch over fragmented, lossy MAVLink 2 links.

Three kinds of numbers are produced (Section 6.1 of the paper):

  exact   message sizes, fragment counts and airtime follow from the standards
          and the framing model (results_sizes.csv, results_tables.tex);
  model   completion times under loss are outputs of a Monte-Carlo
          selective-repeat model under the assumptions stated below
          (results_mc.csv, results_plot.dat, results_links.tex,
          results_burst.*, results_epoch.*, results_cadence.*,
          results_noproc.csv, results_validation.csv);
  inputs  device processing times are parameters of the model (PROC and
          PROC_EPOCH below); they are not produced by this script.

results_numbers.tex holds the figures quoted in the running text of the paper
as LaTeX macros, so that text, tables and plots cannot drift apart.

Usage:   python3 sim_link.py [--runs 10000] [--seed 1] [--rtt 0.020]
Python:  standard library only (tested with Python 3.10-3.13).
"""
import argparse, csv, math, random, statistics

# ---------------------------------------------------------------------------
# Primitive sizes (bytes) -- exact, from the standards
# ---------------------------------------------------------------------------
MLKEM768_PK, MLKEM768_CT = 1184, 1088        # FIPS 203
MLDSA65_PK, MLDSA65_SIG = 1952, 3309         # FIPS 204
X25519_PK = 32
P256_PK, ECDSA_SIG = 64, 64                  # uncompressed point (x, y) / (r, s)
NONCE, MAC = 16, 32                          # 128-bit nonce, HMAC-SHA-256 tag
TYPE, IDS = 1, 2                             # message type; two 1-byte MAVLink system ids

# MAVLink 2 framing (mavlink.io): 10-byte header + 2-byte CRC, optional 13-byte
# signature (not used by KESTREL); max payload 255 bytes.
MAV_HDR, MAV_CRC, MAV_SIG = 10, 2, 13
MAV_MAX_PAYLOAD = 255
FRAG_HDR = 4                                 # transfer id, index, count, flags
FRAG_PAYLOAD = MAV_MAX_PAYLOAD - FRAG_HDR    # 251 useful bytes per fragment
ACK_FRAME = MAV_HDR + MAV_CRC + 8            # selective ACK: 8-byte bitmap payload

def frames(nbytes):
    return math.ceil(nbytes / FRAG_PAYLOAD)

def airtime(payload_bytes, rate_bps):
    """Airtime of one MAVLink 2 frame with the given payload (8N1: 10 bits per byte)."""
    return (MAV_HDR + MAV_CRC + payload_bytes) * 10 / rate_bps

def frag_payloads(nbytes):
    n = frames(nbytes)
    return [MAV_MAX_PAYLOAD] * (n - 1) + [FRAG_HDR + nbytes - (n - 1) * FRAG_PAYLOAD]

def msg_airtime(nbytes, rate_bps):
    return sum(airtime(s, rate_bps) for s in frag_payloads(nbytes))

# ---------------------------------------------------------------------------
# Protocol message sizes
# ---------------------------------------------------------------------------
K_HYB = "KESTREL (KEM-only, hybrid)"
K_PQ = "KESTREL (KEM-only, PQ-only)"
S_PDK = "Signed-KEM (ML-DSA-65 + ML-KEM-768, pre-distributed pks)"
S_INB = "Signed-KEM (ML-DSA-65 + ML-KEM-768, keys in-band)"
C_ECC = "Classical ECDHE+ECDSA (P-256, pre-distributed pks)"
K_EPOCH = "KESTREL epoch (r1: pk_R + tag, r2: ct_R + tag)"

SCHEMES = {
  K_HYB: [TYPE + IDS + MLKEM768_PK + X25519_PK + MLKEM768_CT + NONCE,      # m1
          TYPE + MLKEM768_CT + MLKEM768_CT + X25519_PK + NONCE + MAC,      # m2
          TYPE + MAC],                                                     # m3
  K_PQ:  [TYPE + IDS + MLKEM768_PK + MLKEM768_CT + NONCE,
          TYPE + MLKEM768_CT + MLKEM768_CT + NONCE + MAC,
          TYPE + MAC],
  S_PDK: [TYPE + IDS + MLKEM768_PK + NONCE,
          TYPE + MLKEM768_CT + NONCE + MLDSA65_SIG,
          TYPE + MLDSA65_SIG],
  S_INB: [TYPE + IDS + MLKEM768_PK + NONCE + MLDSA65_PK,
          TYPE + MLKEM768_CT + NONCE + MLDSA65_SIG + MLDSA65_PK,
          TYPE + MLDSA65_SIG],
  C_ECC: [TYPE + IDS + P256_PK + NONCE,
          TYPE + P256_PK + NONCE + ECDSA_SIG,
          TYPE + ECDSA_SIG],
}
RATCHET = {K_EPOCH: [TYPE + MLKEM768_PK + MAC, TYPE + MLKEM768_CT + MAC]}   # r1, r2
RATES = {"SiK 57.6 kbps": 57_600, "250 kbps": 250_000, "1 Mbps": 1_000_000}
SIK = "SiK 57.6 kbps"

# ---------------------------------------------------------------------------
# Model inputs: device processing per handshake / per epoch in seconds (UAV, GCS)
# ---------------------------------------------------------------------------
# KESTREL: UAV value = handshake cost on the ESP32-S3 (Table "Device cost" of the
# paper, 63.5 ms) rounded up; GCS value = conservative 5 ms allowance (the cost
# on an x86-64 workstation is below 1 ms).
# Baselines: ESTIMATES assembled from the same primitive costs and from published
# ML-DSA-65 / P-256 microcontroller timings (see Section 6.3 of the paper).
PROC = {
  K_HYB: (0.064, 0.005),
  S_PDK: (0.190, 0.010),     # estimate; dominated by ML-DSA-65 signing on the UAV
  C_ECC: (0.022, 0.002),     # estimate; ECDH + ECDSA on the UAV
}
PROC_EPOCH = (0.028, 0.005)  # KESTREL epoch: UAV 27.9 ms rounded up; GCS allowance

# ---------------------------------------------------------------------------
# Loss processes
# ---------------------------------------------------------------------------
class Channel:
    """Frame-loss process, sampled once per transmitted frame (data or ACK).

    burst=None : independent losses with probability p.
    burst=L    : Gilbert-Elliott chain advanced once per transmitted frame; frames
                 sent in the Bad state are lost, frames sent in the Good state are
                 delivered. Stationary loss rate p, mean burst length L frames:
                 P(Bad->Good) = 1/L, P(Good->Bad) = p / (L (1 - p)).
                 The chain does not advance while the link is idle, i.e. a burst
                 persists across turnarounds (conservative).
    """
    def __init__(self, p, rng, burst=None):
        self.p, self.rng, self.burst = p, rng, burst
        if burst and p > 0:
            self.r = 1.0 / burst
            self.q = p * self.r / (1.0 - p)
            self.bad = rng.random() < p          # start in the stationary distribution
    def lost(self):
        if self.p <= 0:
            return False
        if not self.burst:
            return self.rng.random() < self.p
        if self.bad:
            if self.rng.random() < self.r: self.bad = False
        else:
            if self.rng.random() < self.q: self.bad = True
        return self.bad

# ---------------------------------------------------------------------------
# Selective-repeat delivery of one fragmented message
# ---------------------------------------------------------------------------
def deliver(nbytes, rate, ch, rtt, ack_loss=True):
    """Returns (elapsed, on_air, n_data_tx, n_rounds) for one message.

    Round: the sender transmits a set of fragments, then waits one turnaround
    (rtt) for a selective ACK carrying the bitmap of received fragments.
      - first round: all fragments;
      - after an ACK: exactly the fragments the bitmap reports missing;
      - if no ACK arrives (ACK lost): after a timeout of one further rtt the
        sender repeats the last fragment of the round, which solicits a fresh ACK.
    The message is complete when the sender receives an ACK that reports no
    missing fragment. Data fragments and ACKs see the same loss process.
    """
    sizes = frag_payloads(nbytes)
    n = len(sizes)
    missing = set(range(n))            # receiver's view
    to_send = list(range(n))           # what the sender transmits in this round
    t = air = 0.0
    ntx = rounds = 0
    ack_air = ACK_FRAME * 10 / rate
    while True:
        rounds += 1
        for i in to_send:
            a = airtime(sizes[i], rate)
            t += a; air += a; ntx += 1
            if not ch.lost():
                missing.discard(i)
        t += rtt + ack_air; air += ack_air          # turnaround + selective ACK
        if ack_loss and ch.lost():                  # ACK lost: time out, poll
            t += rtt
            to_send = [to_send[-1]]
            continue
        if not missing:
            return t, air, ntx, rounds
        to_send = sorted(missing)

def handshake_time(sizes, rate, ch, rtt, proc):
    """Time until the initiator holds the ACK of m3 (both ends know the handshake
    is complete); proc = (t_UAV, t_GCS) device processing per handshake (s)."""
    tD, tG = proc
    t = deliver(sizes[0], rate, ch, rtt)[0] + tG       # m1, then G computes
    t += deliver(sizes[1], rate, ch, rtt)[0] + tD      # m2, then D computes
    t += deliver(sizes[2], rate, ch, rtt)[0]           # m3
    return t

def epoch_time(sizes, rate, ch, rtt, proc):
    """Returns (elapsed, on_air) of one epoch exchange r1/r2 including processing."""
    tD, tG = proc
    t1, a1, _, _ = deliver(sizes[0], rate, ch, rtt)
    t2, a2, _, _ = deliver(sizes[1], rate, ch, rtt)
    return t1 + t2 + tD + tG, a1 + a2

def quantiles(ts):
    ts = sorted(ts); n = len(ts)
    return (statistics.mean(ts), ts[n // 2], ts[int(0.95 * n) - 1], ts[int(0.99 * n) - 1])

def expected_rounds(n, p, kmax=200):
    """E[number of selective-repeat rounds] for n fragments, iid loss p, no ACK loss."""
    return sum(1.0 - (1.0 - p ** k) ** n for k in range(kmax))

SHORT = {K_HYB: "\\textsc{Kestrel} handshake (hybrid)",
         K_PQ: "\\textsc{Kestrel} handshake (PQ-only)",
         S_PDK: "Signed-KEM, pre-distributed keys",
         S_INB: "Signed-KEM, keys in band",
         C_ECC: "ECDHE+ECDSA (P-256)",
         K_EPOCH: "\\textsc{Kestrel} epoch ($r_1$, $r_2$)"}
TAG = {K_HYB: "\\textsc{Kestrel}", S_PDK: "Signed-KEM", C_ECC: "ECDHE+ECDSA"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rtt", type=float, default=0.020, help="link round-trip time incl. turnaround (s)")
    args = ap.parse_args()
    R, rtt = args.runs, args.rtt
    def stream(*label):                      # one independent, reproducible stream per experiment cell
        return random.Random("%d|%s" % (args.seed, "|".join(str(x) for x in label)))
    macros = {}

    # ---- exact: sizes / fragments / airtime ---------------------------------
    with open("results_sizes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "m1", "m2", "m3", "total_bytes", "fragments"] + ["airtime_s@%s" % k for k in RATES])
        for name, sz in list(SCHEMES.items()) + list(RATCHET.items()):
            row = sz + [0] * (3 - len(sz))
            w.writerow([name] + row + [sum(sz), sum(frames(s) for s in sz)]
                       + ["%.3f" % sum(msg_airtime(s, r) for s in sz) for r in RATES.values()])
    with open("results_tables.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- message sizes and fragmentation\n")
        f.write("\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule\n")
        f.write("Scheme & $m_1$ & $m_2$ & $m_3$ & Total (B) & Frames & Airtime 57.6\\,kbps (s) & Airtime 1\\,Mbps (s)\\\\\\midrule\n")
        for name, sz in list(SCHEMES.items()) + list(RATCHET.items()):
            a1 = sum(msg_airtime(s, RATES[SIK]) for s in sz); a3 = sum(msg_airtime(s, RATES["1 Mbps"]) for s in sz)
            third = str(sz[2]) if len(sz) > 2 else "--"
            if name == K_EPOCH: f.write("\\midrule\n")
            f.write("%s & %d & %d & %s & %d & %d & %.2f & %.3f\\\\\n" % (SHORT[name], sz[0], sz[1], third, sum(sz), sum(frames(s) for s in sz), a1, a3))
        f.write("\\bottomrule\\end{tabular}\n")

    # ---- model validation against closed forms (iid loss, no ACK loss) ------
    with open("results_validation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fragments", "loss", "runs", "mean_tx_sim", "mean_tx_closed_form", "rel_err_tx", "mean_rounds_sim", "mean_rounds_closed_form", "rel_err_rounds"])
        worst = 0.0
        for nbytes in (SCHEMES[K_HYB][0], SCHEMES[S_PDK][1]):
            n = frames(nbytes)
            for p in (0.05, 0.10, 0.20):
                rng = stream("validation", n, p); V = 10 * R
                tx = rd = 0
                for _ in range(V):
                    _, _, a, b = deliver(nbytes, RATES[SIK], Channel(p, rng), rtt, ack_loss=False)
                    tx += a; rd += b
                tx /= V; rd /= V
                ctx, crd = n / (1 - p), expected_rounds(n, p)
                e1, e2 = abs(tx - ctx) / ctx, abs(rd - crd) / crd
                worst = max(worst, e1, e2)
                w.writerow([n, p, V, "%.4f" % tx, "%.4f" % ctx, "%.5f" % e1, "%.4f" % rd, "%.4f" % crd, "%.5f" % e2])
    macros["ValWorstPct"] = "%.1f" % (100 * worst)
    print("validation: worst relative error %.4f" % worst)

    # ---- model: handshake completion time, independent loss ------------------
    losses = [0.0, 0.01, 0.05, 0.10, 0.20]
    mc = {}
    for name in (K_HYB, S_PDK, C_ECC):
        for rname, rate in RATES.items():
            for p in losses:
                rng = stream("iid", name, rname, p)
                mc[(name, rname, p)] = quantiles([handshake_time(SCHEMES[name], rate, Channel(p, rng), rtt, PROC[name]) for _ in range(R)])
    with open("results_mc.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "link", "frag_loss", "mean_s", "p50_s", "p95_s", "p99_s"])
        for (name, rname, p), q in mc.items():
            w.writerow([name, rname, p] + ["%.3f" % x for x in q])
    with open("results_plot.dat", "w") as f:
        f.write("# loss  kestrel_p50  kestrel_p95  signed_p50  signed_p95  ecc_p50  ecc_p95   (SiK 57.6 kbps)\n")
        for p in losses:
            f.write("%.2f %s\n" % (p, " ".join("%.3f %.3f" % (mc[(nm, SIK, p)][1], mc[(nm, SIK, p)][2]) for nm in (K_HYB, S_PDK, C_ECC))))
    with open("results_links.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- median (95th percentile) completion time per link class\n")
        f.write("\\begin{tabular}{@{}llrrr@{}}\\toprule\nScheme & Link & $p=0$ & $p=0.05$ & $p=0.2$\\\\\\midrule\n")
        for name in (K_HYB, S_PDK, C_ECC):
            for rname in RATES:
                f.write("%s & %s & %s\\\\\n" % (TAG[name], rname, " & ".join("%.2f (%.2f)" % (mc[(name, rname, p)][1], mc[(name, rname, p)][2]) for p in (0.0, 0.05, 0.20))))
        f.write("\\bottomrule\\end{tabular}\n")

    # ---- model: sensitivity to the processing inputs (processing set to zero) -
    nop = {}
    with open("results_noproc.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "link", "frag_loss", "mean_s", "p50_s", "p95_s", "p99_s"])
        for name in (K_HYB, S_PDK):
            for p in (0.0, 0.20):
                rng = stream("iid", name, SIK, p)        # same stream as above: identical loss patterns
                nop[(name, p)] = quantiles([handshake_time(SCHEMES[name], RATES[SIK], Channel(p, rng), rtt, (0.0, 0.0)) for _ in range(R)])
                w.writerow([name, SIK, p] + ["%.3f" % x for x in nop[(name, p)]])

    # ---- model: handshake completion time, burst loss (Gilbert-Elliott) ------
    bursts = [None, 4, 8]
    bl = {}
    for name in (K_HYB, S_PDK):
        for p in (0.05, 0.10, 0.20):
            for L in bursts:
                if L is None:
                    bl[(name, p, L)] = mc[(name, SIK, p)]
                else:
                    rng = stream("burst", name, p, L)
                    bl[(name, p, L)] = quantiles([handshake_time(SCHEMES[name], RATES[SIK], Channel(p, rng, burst=L), rtt, PROC[name]) for _ in range(R)])
    with open("results_burst.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "link", "frag_loss", "mean_burst_frames", "mean_s", "p50_s", "p95_s", "p99_s"])
        for (name, p, L), q in bl.items():
            w.writerow([name, SIK, p, "iid" if L is None else L] + ["%.3f" % x for x in q])
    with open("results_burst.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- burst-loss sensitivity, 57.6 kbps, median (95th percentile) in s\n")
        f.write("\\begin{tabular}{@{}llrrr@{}}\\toprule\nScheme & Loss process & $p=0.05$ & $p=0.1$ & $p=0.2$\\\\\\midrule\n")
        for name in (K_HYB, S_PDK):
            for L in bursts:
                lab = "independent" if L is None else "bursts, mean %d frames" % L
                f.write("%s & %s & %s\\\\\n" % (TAG[name], lab, " & ".join("%.2f (%.2f)" % (bl[(name, p, L)][1], bl[(name, p, L)][2]) for p in (0.05, 0.10, 0.20))))
            if name == K_HYB: f.write("\\midrule\n")
        f.write("\\bottomrule\\end{tabular}\n")

    # ---- model: epoch exchange under loss, cadence trade-off ------------------
    ep = {}
    for p in (0.0, 0.05, 0.10, 0.20):
        for L in (None, 8):
            if p == 0.0 and L: continue
            rng = stream("epoch", p, L)
            runs = [epoch_time(RATCHET[K_EPOCH], RATES[SIK], Channel(p, rng, burst=L), rtt, PROC_EPOCH) for _ in range(R)]
            ep[(p, L)] = (quantiles([x[0] for x in runs]), statistics.mean(x[1] for x in runs))
    with open("results_epoch.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["link", "frag_loss", "mean_burst_frames", "mean_s", "p50_s", "p95_s", "p99_s", "mean_on_air_s"])
        for (p, L), (q, a) in ep.items():
            w.writerow([SIK, p, "iid" if L is None else L] + ["%.3f" % x for x in q] + ["%.3f" % a])
    with open("results_epoch.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- epoch exchange (r1, r2) on 57.6 kbps\n")
        f.write("\\begin{tabular}{@{}lrrrr@{}}\\toprule\nLoss process & Median (s) & 95th pct. (s) & 99th pct. (s) & Mean airtime (s)\\\\\\midrule\n")
        for (p, L), (q, a) in ep.items():
            lab = "no loss" if p == 0 else ("$p=%.2g$, independent" % p if L is None else "$p=%.2g$, bursts of %d" % (p, L))
            f.write("%s & %.2f & %.2f & %.2f & %.2f\\\\\n" % (lab, q[1], q[2], q[3], a))
        f.write("\\bottomrule\\end{tabular}\n")
    cad = [15, 30, 60, 120, 300]
    a0, a20 = ep[(0.0, None)][1], ep[(0.20, None)][1]
    t0, t20 = ep[(0.0, None)][0][1], ep[(0.20, None)][0][3]          # median at p=0; 99th pct. at p=0.2
    with open("results_cadence.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["T_e_s", "airtime_share_p0", "airtime_share_p0.2", "exposure_bound_p0_s", "exposure_bound_p0.2_p99_s"])
        for Te in cad:
            w.writerow([Te, "%.5f" % (a0 / Te), "%.5f" % (a20 / Te), "%.2f" % (Te + 2 * t0), "%.2f" % (Te + 2 * t20)])
    with open("results_cadence.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- epoch cadence trade-off on 57.6 kbps\n")
        f.write("\\begin{tabular}{@{}rrrrr@{}}\\toprule\n")
        f.write("& \\multicolumn{2}{c}{Share of link airtime (\\%)} & \\multicolumn{2}{c}{Exposure bound $T_e+2t_{\\mathrm{ep}}$ (s)}\\\\\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
        f.write("$T_e$ (s) & $p=0$ & $p=0.2$ & $p=0$ & $p=0.2$\\\\\\midrule\n")
        for Te in cad:
            f.write("%d & %.2f & %.2f & %.1f & %.1f\\\\\n" % (Te, 100 * a0 / Te, 100 * a20 / Te, Te + 2 * t0, Te + 2 * t20))
        f.write("\\bottomrule\\end{tabular}\n")

    # ---- figures quoted in the running text ----------------------------------
    tot = {k: sum(v) for k, v in SCHEMES.items()}; fr = {k: sum(frames(s) for s in v) for k, v in SCHEMES.items()}
    etot = sum(RATCHET[K_EPOCH]); eair = sum(msg_airtime(s, RATES[SIK]) for s in RATCHET[K_EPOCH])
    m = macros
    m["SaveBytesPdk"] = "%.0f" % (100 * (1 - tot[K_HYB] / tot[S_PDK]))            # KESTREL vs signed, fewer bytes (%)
    m["SaveBytesInb"] = "%.0f" % (100 * (1 - tot[K_HYB] / tot[S_INB]))
    m["MoreBytesPdk"] = "%.0f" % (100 * (tot[S_PDK] / tot[K_HYB] - 1))            # signed vs KESTREL, more bytes (%)
    m["MoreFramesPdk"] = "%.0f" % (100 * (fr[S_PDK] / fr[K_HYB] - 1))
    m["SaveFramesPdk"] = "%.0f" % (100 * (1 - fr[K_HYB] / fr[S_PDK]))
    m["HybridSharePct"] = "%.1f" % (100 * 2 * X25519_PK / tot[K_HYB])
    m["ClassicRatio"] = "%.0f" % (tot[K_HYB] / tot[C_ECC])
    m["EpochAir"] = "%.2f" % eair
    m["EpochAirAck"] = "%.2f" % a0
    m["EpochSharePct"] = "%.2f" % (100 * a0 / 60)
    for nm, tg in ((K_HYB, "Kes"), (S_PDK, "Sig"), (C_ECC, "Ecc")):
        for p, pt in ((0.0, "Zero"), (0.20, "Twenty")):
            q = mc[(nm, SIK, p)]
            m[tg + "Med" + pt] = "%.2f" % q[1]; m[tg + "Nf" + pt] = "%.2f" % q[2]
    for rname, rt in (("250 kbps", "Mid"), ("1 Mbps", "Fast")):
        for nm, tg in ((K_HYB, "Kes"), (S_PDK, "Sig")):
            m[tg + rt + "MedZero"] = "%.2f" % mc[(nm, rname, 0.0)][1]
            m[tg + rt + "MedTwenty"] = "%.2f" % mc[(nm, rname, 0.20)][1]
    for pt, p in (("Zero", 0.0), ("Twenty", 0.20)):
        k, s = mc[(K_HYB, SIK, p)], mc[(S_PDK, SIK, p)]
        m["AdvMed" + pt] = "%.0f" % (100 * (1 - k[1] / s[1])); m["AdvNf" + pt] = "%.0f" % (100 * (1 - k[2] / s[2]))
        k, s = nop[(K_HYB, p)], nop[(S_PDK, p)]
        m["NoProcKesMed" + pt] = "%.2f" % k[1]; m["NoProcSigMed" + pt] = "%.2f" % s[1]
        m["NoProcAdvMed" + pt] = "%.0f" % (100 * (1 - k[1] / s[1]))
    for L, lt in ((4, "BurstFour"), (8, "BurstEight")):
        for nm, tg in ((K_HYB, "Kes"), (S_PDK, "Sig")):
            q = bl[(nm, 0.20, L)]
            m[tg + lt + "Med"] = "%.2f" % q[1]; m[tg + lt + "Nf"] = "%.2f" % q[2]
        m["Adv" + lt + "Nf"] = "%.0f" % (100 * (1 - bl[(K_HYB, 0.20, L)][2] / bl[(S_PDK, 0.20, L)][2]))
    m["EpochMedZero"] = "%.2f" % ep[(0.0, None)][0][1]
    m["EpochMedTwenty"] = "%.2f" % ep[(0.20, None)][0][1]
    m["EpochNnTwenty"] = "%.2f" % ep[(0.20, None)][0][3]
    m["EpochNnTwentyBurst"] = "%.2f" % ep[(0.20, 8)][0][3]
    m["ExposureSixty"] = "%.1f" % (60 + 2 * t20)
    with open("results_numbers.tex", "w") as f:
        f.write("% auto-generated by sim_link.py -- figures quoted in the running text\n")
        for k in sorted(m):
            f.write("\\newcommand{\\num%s}{%s}\n" % (k, m[k]))

    for (name, rname, p), q in mc.items():
        if rname == SIK:
            print("%-28s p=%.2f mean=%.3f p50=%.3f p95=%.3f p99=%.3f" % (name[:28], p, q[0], q[1], q[2], q[3]))

if __name__ == "__main__":
    main()
