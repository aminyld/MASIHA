#!/usr/bin/env python3
"""The read-out of the hybrid decoder: one ridge regression over the spiking networks and the filter-bank network.

Usage: hybrid_export.py <members> <fb_net.npz> <data dir> <out dir> [options]
  <members>     the model.pt files of snn_train.py, separated by commas (the spiking networks)
  <fb_net.npz>  the filter-bank network of fb_train.py

Per session: the hidden spikes of the spiking networks and the outputs of the filter-bank network over the training
and validation blocks, both from their integer models; one ridge regression of the velocity on the spikes behind the
read-out integrators and on the filter-bank network's hidden layer 2, directly and behind two leaky integrators (the
taps 0, 3 and 5 of pipeline/fbs_int.py), all behind the output high-pass; integer read-out weights for both parts
with one gain per axis, and one output shift per tap of the filter-bank part, shared by the sessions. The circuit
adds the two parts as
    out[i] = out_fb[i] + ((out_snn[i] << 2) >>> Q[i])
with one shift Q per session and axis (0..15, part of the session's image; the spiking part is scaled by 4 down to
1/8192), chosen so that the largest weights of both parts use their ranges (8 bits in the filter-bank part, w_bits in the spiking part). Writes
<out dir>/<session>/model.npz (the spiking part, as export.py does, plus Q), <out dir>/fb.npz (the filter-bank part
with its read-out) and <out dir>/hybrid.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fbs_int as FI                                                             # noqa: E402
from export import SESSIONS, joint_network                                       # noqa: E402
from snn_m2 import M2, feature_blocks, output_shifts, r2_neurobench, readout_only  # noqa: E402


QOFF = 2          # the circuit shifts the spiking part's output left by 2 before the session's right shift Q


def leak(X, a, b=1.0):
    """F[t] = a F[t-1] + b X[t] along the first axis, from rest (float64)."""
    F = np.empty_like(X); st = np.zeros(X.shape[1])
    for t in range(len(X)):
        st = a * st + b * X[t]; F[t] = st
    return F


def fb_basis(h2, khp):
    """The read-out signals of the filter-bank part in floats: h2, and h2 behind the two leaky integrators in gain
    form (F[t] = (1 - 2^-k) F[t-1] + h2[t], as the circuit's Z3 and Z5 without the floors); all behind the high-pass."""
    h = np.ascontiguousarray(h2, dtype=np.float64)
    M = np.concatenate([h] + [leak(h, 1.0 - 2.0 ** -k) for k in FI.RK], axis=1)
    if khp > 0:
        M = M - leak(M, 1.0 - 2.0 ** -khp, 2.0 ** -khp)
    return M


def fit_joint(raster, M, labels, k2, lam, null_raster, null_weight, hp, recency=0.0):
    """Ridge regression on the features of both parts, scaled to unit variance, penalty lam x bins. The bins of the
    silent input (null_raster; the filter-bank part is zero there) pull the output to rest. With recency > 0 a bin
    counts 1 at the start of the data and 1 + recency at its end (the test block follows the end). Returns the
    weights of the spiking part (R, H, 2) and of the filter-bank part (D, 2)."""
    n, H = raster.shape; Ps = H * len(k2); P = Ps + M.shape[1]
    s1, s2, sy = np.zeros(P), np.zeros((P, P)), np.zeros((P, 2))
    wt = 1.0 + recency * np.arange(n) / float(n)
    for lo, F in feature_blocks(raster, k2, hp=hp):
        Z = np.concatenate([F, M[lo:lo + len(F)]], axis=1); w = wt[lo:lo + len(F), None]; Zw = Z * w
        s1 += Zw.sum(0); s2 += Zw.T @ Z; sy += Zw.T @ labels[lo:lo + len(F)]
    wsum = float(wt.sum()); ysum = (labels * wt[:, None]).sum(0); ym = ysum / wsum; n = wsum
    if null_raster is not None and null_weight > 0:
        for lo, F in feature_blocks(null_raster, k2, hp=hp):
            s1[:Ps] += null_weight * F.sum(0); s2[:Ps, :Ps] += null_weight * (F.T @ F); sy[:Ps] += null_weight * np.outer(F.sum(0), ym)
        wsum += null_weight * len(null_raster); ysum = ysum + null_weight * len(null_raster) * ym
    mu, yw = s1 / wsum, ysum / wsum
    G = s2 - wsum * np.outer(mu, mu); b = sy - wsum * np.outer(mu, yw)
    var = np.clip(np.diag(G) / wsum, 1e-18, None)
    W = np.linalg.solve(G + lam * n * np.diag(var), b)
    return np.stack([W[r * H:(r + 1) * H] for r in range(len(k2))]), W[Ps:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("members"); ap.add_argument("fb_net", type=Path); ap.add_argument("data", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--k2", default="4,6,8"); ap.add_argument("--lam", type=float, default=0.3); ap.add_argument("--hp", type=int, default=11)
    ap.add_argument("--v_bits", type=int, default=14); ap.add_argument("--w_bits", type=int, default=12)
    ap.add_argument("--null_bins", type=int, default=5000); ap.add_argument("--null_weight", type=float, default=10.0)
    ap.add_argument("--recency", type=float, default=0.0, help="a bin at the end of the data counts 1 + this, one at the start 1")
    ap.add_argument("--cache", type=Path, default=None, help="keep the hidden spikes and filter-bank outputs here (for repeated fits)")
    a = ap.parse_args()
    cks = [torch.load(p, map_location="cpu", weights_only=True) for p in a.members.split(",")]
    params = {k: torch.cat([c["params"][k] for c in cks], 0) for k in ("w1", "wr", "bias")}
    k2 = [int(x) for x in a.k2.split(",")]
    W1, Wr, k1, Bs = joint_network(params, torch.cat([c["k1"] for c in cks], 0)); H = W1.shape[1]
    fb = np.load(a.fb_net); meta = json.loads(str(fb["meta_json"])); khp, H2 = meta["khp"], meta["H2"]
    assert tuple(meta["ks"]) == FI.K and tuple(meta["qs"]) == FI.QS, "the circuit has these filter constants"
    assert khp == a.hp, "both parts must use the same high-pass"
    assert np.abs(fb["Win"]).max() <= 7, "the circuit stores 4 bits per weight of the input projection"
    st_all = {}
    keep = []
    for i, s in enumerate(SESSIONS):
        d = np.load(a.data / f"{s}.npz"); tr, va = d["ind_train"], d["ind_val"]; lo, hi = int(tr[0]), int(va[-1]) + 1
        sp = d["spikes"][lo:hi] > 0; lab = d["vel"][lo:hi].astype(np.float64)
        net = M2(W1, Wr, Bs[i], np.zeros((len(k2), H, 2)), k1, k2, [0] * len(k2), 256, a.v_bits, 0, a.w_bits)
        cf = None if a.cache is None else a.cache / f"{s}.npz"
        if cf is not None and cf.exists():
            z = np.load(cf); raster, null, h2 = (np.unpackbits(z["raster"], axis=1)[:, :H].astype(bool),
                                                   np.unpackbits(z["null"], axis=1)[:, :H].astype(bool), z["h2"].astype(np.int64))
            n_spk = raster.sum(1)
        else:
            _, n_spk, raster = net.run(sp, return_spikes=True)
            _, _, null = net.run(np.zeros((a.null_bins, 96), dtype=bool), return_spikes=True)
            st = {}; h2 = FI.replay(sp, fb["Win"][i], fb["W1"], fb["W2"], st); FI.check_widths(st); st_all[s] = st
            if cf is not None:
                a.cache.mkdir(parents=True, exist_ok=True)
                np.savez(cf, raster=np.packbits(np.asarray(raster, dtype=bool), axis=1), null=np.packbits(np.asarray(null, dtype=bool), axis=1),
                         h2=np.asarray(h2).astype(np.int16))
        ws, cf = fit_joint(raster, fb_basis(h2, khp), lab, k2, a.lam, null, a.null_weight, a.hp, a.recency)
        keep.append((raster, h2, lab, ws, [cf[t * H2:(t + 1) * H2] for t in range(3)]))
        print(f"{s}: {hi - lo} bins, {n_spk.mean():.2f} hidden spikes per bin", flush=True)
    s2 = output_shifts([k[3] for k in keep], k2)
    ms = [np.abs(np.stack([k[3][r] * 2.0 ** s2[r] for r in range(len(k2))])).max(axis=(0, 1)) for k in keep]      # (2,) per session
    # the output shifts of the taps of the filter-bank part, shared by the sessions: the largest weight of every tap
    # comes to the size of the largest weight of tap 0 (the weights behind the integrators are smaller by their gain)
    mt = [max(float(np.abs(k[4][t]).max()) for k in keep) for t in range(3)]
    SF = [int(np.clip(np.round(np.log2(mt[0] / mt[t])), 0, 24)) for t in range(3)]
    mf = [np.max([np.abs(k[4][t] * 2.0 ** SF[t]).max(0) for t in range(3)], 0) for k in keep]                     # (2,) per session
    wmax = float(2 ** (a.w_bits - 1) - 1)
    report = {"members": len(cks), "neurons": H, "k2": k2, "s2": s2, "hp": a.hp, "lam": a.lam, "fb_shifts": SF, "fb_ranges": st_all,
              "sessions": {}}
    fbz = {"W1": fb["W1"], "W2": fb["W2"], "meta_json": fb["meta_json"], "S": np.array(SF)}
    for i, s in enumerate(SESSIONS):
        raster, h2, lab, ws, cf = keep[i]
        q_ideal = np.log2(mf[i] / ms[i] * wmax / 127.0)                           # both parts at full range
        Q = np.clip(np.round(q_ideal) + QOFF, 0, 15).astype(np.int64)            # (2,): one shift per axis
        g = np.maximum(mf[i] / 127.0, ms[i] * 2.0 ** (Q - QOFF) / wmax)           # label units per unit of the output
        W2 = np.rint(np.stack([ws[r] * 2.0 ** s2[r] for r in range(len(k2))]) * 2.0 ** (Q - QOFF) / g).astype(np.int64)
        Wf = np.stack([np.clip(np.rint(cf[t] * 2.0 ** SF[t] / g), -127, 127) for t in range(3)]).astype(np.int64)   # (3, H2, 2)
        st = {}; Y = FI.readout(h2, Wf, SF, khp, st) + ((readout_only(raster, W2, k2, s2, a.hp, a.w_bits) << QOFF) >> Q)
        aa, bb = np.zeros(2), np.zeros(2)
        for c in range(2):
            A = np.stack([Y[:, c].astype(np.float64), np.ones(len(Y))], 1); aa[c], bb[c] = np.linalg.lstsq(A, lab[:, c], rcond=None)[0]
        aa, bb = np.round(aa, 12), np.round(bb, 12)
        rs = {"r2_fit": r2_neurobench(aa * Y + bb, lab), "max_abs_out": int(np.abs(Y).max()), "a": aa.tolist(), "b": bb.tolist(),
              "max_w2": int(np.abs(W2).max()), "max_wfb": int(np.abs(Wf).max()), "Q": Q.tolist(), "q_ideal": np.round(q_ideal, 2).tolist()}
        d = np.load(a.data / f"{s}.npz"); te = d["ind_test"]; t0, t1 = int(te[0]), int(te[-1]) + 1
        if np.isfinite(d["vel"][t0:t1]).all() and (d["spikes"][t0:t1] > 0).any():   # the test block is not blanked
            spt = d["spikes"][t0:t1] > 0
            ys, _ = M2(W1, Wr, Bs[i], W2, k1, k2, s2, 256, a.v_bits, a.hp, a.w_bits).run(spt)
            stt = {}; h2t = FI.replay(spt, fb["Win"][i], fb["W1"], fb["W2"], stt); FI.check_widths(stt)
            st2 = {}; yf = FI.readout(h2t, Wf, SF, khp, st2); st = {k: max(st[k], st2[k]) for k in st}
            rs["fb_changed_per_bin_test"] = list(stt["changed"])
            lt = d["vel"][t0:t1].astype(np.float64)
            rs["r2_test"] = r2_neurobench(aa * (yf + ((ys << QOFF) >> Q)) + bb, lt)
            rs["r2_test_fb_alone"] = r2_neurobench(aa * yf + bb, lt); rs["r2_test_snn_alone"] = r2_neurobench(aa * ((ys << QOFF) >> Q) + bb, lt)
        report["sessions"][s] = rs
        out = a.out / s; out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "model.npz", W1=W1.astype(np.int8), Wr=Wr.astype(np.int8), B=Bs[i].astype(np.int8), W2=W2.astype(np.int16), k1=k1,
                 k2=np.array(k2), s2=np.array(s2), hp=a.hp, v_bits=a.v_bits, w_bits=a.w_bits, a=aa, b=bb, Q=Q)
        FI.check_widths(dict(drive=0, filt=0, a1=0, a2=0, f_clips=0, **st)); rs["fb_readout_ranges"] = st
        fbz[f"{s}__Q"] = Q
        for nm, w in (("Win", fb["Win"][i]), ("V", Wf), ("a", aa)): fbz[f"{s}__{nm}"] = w
        print(f"{s}: " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rs.items() if k not in ("a", "b")), flush=True)
    if all("r2_test" in r for r in report["sessions"].values()):
        report["r2_test_mean"] = float(np.mean([r["r2_test"] for r in report["sessions"].values()])); print("mean test R²", round(report["r2_test_mean"], 4))
    np.savez(a.out / "fb.npz", **fbz)
    json.dump(report, open(a.out / "hybrid.json", "w"), indent=1)


if __name__ == "__main__":
    main()
