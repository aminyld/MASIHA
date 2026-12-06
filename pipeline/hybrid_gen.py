#!/usr/bin/env python3
"""The generated files of a session of the hybrid decoder: rtl/gen/<session>/.

Usage: hybrid_gen.py <models dir> <session> <out dir>

Runs the generator of the spiking networks (gen_rtl.py) into <models dir>/parts/<session>/ and adds the files of the
filter-bank part:
  neat_config.vh   the constants of both parts; those of the filter-bank part are named NEAT_FB_...
  neat_weights.vh  the hardwired weights of both parts (identical for the three sessions); the two layers of the
                   filter-bank network are ROM column modules in the style of smallwave's SNN-FB (pipeline/gen_fb.py
                   there, Apache-2.0): a row is selected by two registered one-hot codes ra = row / 16 and
                   rb = row % 16, and a column forms only the row lines it needs
  neat_weights.hex the session's image: the filter-bank part from 0x0000 (288 words of the input matrix: word
                   3 r + w holds the weights 8 w .. 8 w + 7 of input channel r, 4 bits each; then 72 words of
                   read-out bytes: byte 6 k + t of neuron k, t = w0x, w0y, w3x, w3y, w5x, w5y), the spiking part
                   from 0x0400, and at 0x0800 the output shifts QX (bits 3..0) and QY (bits 11..8)
  affine.json      the affine read-out of the session
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_rtl  # noqa: E402
import fbs_int as FI  # noqa: E402



def pot_code(v):
    """A weight 0, +-1, +-2, +-4 as {sign, magnitude code}: magnitude 00 = 0, 01 = 1, 10 = 2, 11 = 4."""
    return ((1 if v < 0 else 0) << 2) | {0: 0, 1: 1, 2: 2, 4: 3}[abs(int(v))]


def rom_column(name, codes, nbits=3):
    """One ROM column: codes[r] is the word of row r. Only the lines of rows with a non-zero word exist."""
    n_rows = len(codes); na = (n_rows + 15) // 16
    used = [r for r in range(n_rows) if codes[r]]
    L = ["(* keep_hierarchy *)", f"module {name} (input wire [{na - 1}:0] ra, input wire [15:0] rb, output wire [{nbits - 1}:0] w);"]
    if used:
        L.append(f"  wire [{16 * na - 1}:0] l;")
        L += [f"  assign l[{r}] = ra[{r // 16}] & rb[{r % 16}];" for r in used]
    for b in range(nbits):
        rows = [r for r in used if (codes[r] >> b) & 1]
        L.append(f"  assign w[{b}] = " + (" | ".join(f"l[{r}]" for r in rows) if rows else "1'b0") + ";")
    return L + ["endmodule"]


def fb_roms(W1, W2):
    """The Verilog of the two layers: neat_fb_rom_l1 (row = feature, column = neuron of layer 1) and neat_fb_rom_l2."""
    L = [f"// the filter-bank network: layer 1 {W1.shape[0]} x {W1.shape[1]} and layer 2 {W2.shape[0]} x {W2.shape[1]} weight codes; "
         f"non-zero {np.count_nonzero(W1)} and {np.count_nonzero(W2)}"]
    for tag, W in (("1", W1), ("2", W2)):
        n_rows, n_cols = W.shape; na = (n_rows + 15) // 16
        for j in range(n_cols):
            L += rom_column(f"neat_fb_r{tag}_c{j}", [pot_code(W[r, j]) for r in range(n_rows)])
        L.append(f"module neat_fb_rom_l{tag} (input wire [{na - 1}:0] ra, input wire [15:0] rb, output wire [{3 * n_cols - 1}:0] w);")
        L += [f"  neat_fb_r{tag}_c{j} u{j} (.ra(ra), .rb(rb), .w(w[{3 * j + 2}:{3 * j}]));" for j in range(n_cols)]
        L.append("endmodule")
    return "\n".join(L) + "\n"


def fb_image(Win, V):
    """The words of the filter-bank part: [(address, word)]. Win (96, 20) in -8..7, V (3, H2, 2) in -128..127."""
    out = []; nin, P = Win.shape; wpr = (4 * P + 31) // 32
    for r in range(nin):
        bits = 0
        for c in range(P):
            bits |= (int(Win[r, c]) & 0xF) << (4 * c)
        out += [(wpr * r + w, (bits >> (32 * w)) & 0xFFFFFFFF) for w in range(wpr)]
    by = np.stack([V[t // 2][:, t % 2] for t in range(6)], 1).reshape(-1).astype(np.int64) & 0xFF      # byte 6 k + t
    by = np.concatenate([by, np.zeros(-len(by) % 4, np.int64)])
    base = wpr * nin
    out += [(base + j, int(by[4 * j]) | int(by[4 * j + 1]) << 8 | int(by[4 * j + 2]) << 16 | int(by[4 * j + 3]) << 24) for j in range(len(by) // 4)]
    return out

SNN_BASE, Q_ADDR = 0x0400, 0x0800


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path); ap.add_argument("session"); ap.add_argument("out", type=Path)
    a = ap.parse_args()
    s = a.session
    parts = a.models / "parts" / s
    # ---- the spiking part
    argv = sys.argv
    sys.argv = ["gen_rtl.py", str(a.models / s / "model.npz"), str(parts / "snn"), "--rom", "cells"]
    try:
        gen_rtl.main()
    finally:
        sys.argv = argv
    # ---- the filter-bank part
    fb = np.load(a.models / "fb.npz")
    meta = json.loads(str(fb["meta_json"])); S = [int(v) for v in fb["S"]]
    Win, V = fb[f"{s}__Win"].astype(np.int64), fb[f"{s}__V"].astype(np.int64)
    assert np.abs(Win).max() <= 7, "the circuit stores 4 bits per weight of the input matrix"
    assert np.abs(V).max() <= 127 and V.shape == (3, meta["H2"], 2)
    cfg_fb = (f"`define NEAT_FB_H1 {meta['H1']}\n`define NEAT_FB_H2 {meta['H2']}\n`define NEAT_FB_S0 {S[0]}\n"
              f"`define NEAT_FB_S3 {S[1]}\n`define NEAT_FB_S5 {S[2]}\n`define NEAT_FB_KHP {meta['khp']}\n"
              + "".join(f"`define NEAT_FB_DB{b} {n}\n" for b, n in enumerate(FI.DB)))
    words = fb_image(Win, V)
    # ---- joined
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "neat_config.vh").write_text(
        "// GENERATED by pipeline/hybrid_gen.py: the constants of the spiking part, then those of the filter-bank part\n"
        "`ifndef NEAT_CONFIG_VH\n`define NEAT_CONFIG_VH\n" + (parts / "snn" / "neat_config.vh").read_text()
        + "// the filter-bank part\n" + cfg_fb.rstrip() + "\n`endif\n")
    (a.out / "neat_weights.vh").write_text(
        "// GENERATED by pipeline/hybrid_gen.py: the hardwired weights of the spiking part, then those of the "
        "filter-bank part\n" + (parts / "snn" / "neat_weights.vh").read_text()
        + "// ---------------------------------------------------------------- the filter-bank part\n"
        + fb_roms(fb["W1"].astype(np.int64), fb["W2"].astype(np.int64)))
    image = ["// configuration image: @address data (32-bit words): the filter-bank part from 0000, the spiking part "
             "from 0400, the output shifts at 0800"]
    n_fb = n_snn = 0
    for addr, word in words:
        assert addr < SNN_BASE
        image.append(f"@{addr:04x} {word:08x}"); n_fb += 1
    for line in (parts / "snn" / "neat_weights.hex").read_text().splitlines():
        if line.startswith("@"):
            addr = int(line[1:5], 16)
            assert addr < Q_ADDR - SNN_BASE
            image.append(f"@{SNN_BASE + addr:04x} {line[6:]}"); n_snn += 1
    Q = [int(x) for x in np.load(a.models / s / "model.npz")["Q"]]
    assert all(0 <= q <= 15 for q in Q)
    image.append(f"@{Q_ADDR:04x} {Q[0] | (Q[1] << 8):08x}")
    (a.out / "neat_weights.hex").write_text("\n".join(image) + "\n")
    aff = json.loads((parts / "snn" / "affine.json").read_text())
    aff["Q"] = Q
    (a.out / "affine.json").write_text(json.dumps(aff, indent=1) + "\n")
    print(f"wrote {a.out}: image {n_fb} + {n_snn} + 1 words, output shifts {Q}")


if __name__ == "__main__":
    main()
