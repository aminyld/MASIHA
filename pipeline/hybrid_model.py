#!/usr/bin/env python3
"""The integer reference model of the hybrid decoder, and the comparison of an RTL simulation with it.

Usage: hybrid_model.py <models dir> <session> <session .npz> <out.txt> [--block test] [--start 0]
out.txt has one line per bin (bin x y ...), from bin --start of the block on. Exits with status 1 at a mismatch.

    out[i] = out_fb[i] + ((out_snn[i] << 2) >> Q[i])
out_snn is the spiking part (snn_m2.M2), out_fb the filter-bank part (fbs_int.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run(models, session, spikes):
    """The outputs (T, 2) of the hybrid for the binary spikes (T, 96), from reset."""
    import fbs_int as FI
    from snn_m2 import M2
    m = np.load(Path(models) / session / "model.npz")
    fb = np.load(Path(models) / "fb.npz")
    meta = json.loads(str(fb["meta_json"]))
    snn = M2(m["W1"], m["Wr"], m["B"], m["W2"], m["k1"], np.atleast_1d(m["k2"]), np.atleast_1d(m["s2"]), 256,
             int(m["v_bits"]), int(m["hp"]), int(m["w_bits"]))
    ys, n_spk = snn.run(spikes)
    h2 = FI.replay(spikes, fb[f"{session}__Win"], fb["W1"], fb["W2"])
    yf = FI.readout(h2, fb[f"{session}__V"], fb["S"], int(meta["khp"]))
    return yf + ((ys << 2) >> m["Q"].astype(np.int64)), yf, ys, n_spk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path); ap.add_argument("session"); ap.add_argument("npz", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--block", default="test", choices=("train", "val", "test")); ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    d = np.load(a.npz)
    first = int(d["ind_" + a.block][0]) + a.start
    rows = np.loadtxt(a.out, dtype=np.int64, ndmin=2, usecols=(0, 1, 2))
    n = rows.shape[0]
    Y, yf, ys, n_spk = run(a.models, a.session, d["spikes"][first:first + n] > 0)
    bad = np.flatnonzero((Y != rows[:, 1:3]).any(axis=1))
    print(f"bins {n}, mismatching bins {len(bad)}, hidden spikes per bin {n_spk.mean():.3f}")
    if len(bad):
        i = int(bad[0])
        print(f"first mismatch at bin {i}: testbench {rows[i, 1:3].tolist()}, reference {Y[i].tolist()} "
              f"(filter bank {yf[i].tolist()}, spiking {ys[i].tolist()})")
        sys.exit(1)
    print("BIT-EXACT")
