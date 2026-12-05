#!/usr/bin/env python3
# From J.d'Arc's GamAM-MLP entry (submissions/jdarc_1 of the challenge repository, Apache-2.0): the integer reference
# model and the generators of the filter-bank network's Verilog and image. One change: the generated neuron modules
# (neat_l1_nrn_k, neat_l2_nrn_k), which keep their hierarchy, declare their output acc without "signed" (the same 16
# bits, passed through unchanged), because the timing tool of our build of the flow does not read "signed" on a port
# of the synthesised netlist.
"""Bit-exact integer reference model, lossless delta-event PoT3 ROM+MAC generator,
and configuration hex packer for GamAM-MLP (matching rtl/neat_decoder.v).

Sign-Magnitude PoT3 encoding (3 bits per weight):
  code[2]   = sign (0 = +, 1 = -)
  code[1:0] = magnitude (00 = 0, 01 = x1, 10 = x2, 11 = x4)
  Note: 0 is always encoded as 3'b000 (sign=0, mag=00).
"""
from pathlib import Path
import numpy as np

POT3_VAL_TO_CODE = {0: 0, 1: 1, 2: 2, 4: 3, -1: 5, -2: 6, -4: 7}


def sat_signed(x, bits):
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    if x > hi:
        return hi
    if x < lo:
        return lo
    return x


def round_away(x, k):
    if k <= 0:
        return x
    if x >= 0:
        return (x + (1 << (k - 1))) >> k
    return -((-x + (1 << (k - 1))) >> k)


def emit_l1_nrn(k, W1_int):
    """Emit atomic (* keep_hierarchy *) 80x3b ROM + persistent delta PoT3 neuron for L1 neuron k in 0..95."""
    lines = [
        "(* keep_hierarchy *)",
        f"module neat_l1_nrn_{k} (",
        "  input  wire               mac_clk,",
        "  input  wire               reset,",
        "  input  wire               rom_en,",
        "  input  wire               mac_en,",
        "  input  wire [6:0]         rom_addr,",
        "  input  wire               d_sign,",
        "  input  wire [7:0]         d_mag,",
        "  output wire [15:0]        acc",
        ");",
        "  reg [2:0] rom_code;",
        "  always @* begin",
        "    case (rom_addr)",
    ]
    for r in range(80):
        c = POT3_VAL_TO_CODE[int(W1_int[r, k])]
        if c != 0:
            lines.append(f"      7'd{r:2d}: rom_code = 3'd{c};")
    lines += [
        "      default: rom_code = 3'd0;",
        "    endcase",
        "  end",
        "  neat_pot3_nrn u_nrn (",
        "    .mac_clk(mac_clk), .reset(reset), .rom_en(rom_en), .mac_en(mac_en),",
        "    .rom_code(rom_code), .d_sign(d_sign), .d_mag(d_mag), .acc(acc)",
        "  );",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def emit_l2_nrn(k, W2_int):
    """Emit atomic (* keep_hierarchy *) 96x3b ROM + persistent delta PoT3 neuron for L2 neuron k in 0..47."""
    lines = [
        "(* keep_hierarchy *)",
        f"module neat_l2_nrn_{k} (",
        "  input  wire               mac_clk,",
        "  input  wire               reset,",
        "  input  wire               rom_en,",
        "  input  wire               mac_en,",
        "  input  wire [6:0]         rom_addr,",
        "  input  wire               d_sign,",
        "  input  wire [7:0]         d_mag,",
        "  output wire [15:0]        acc",
        ");",
        "  reg [2:0] rom_code;",
        "  always @* begin",
        "    case (rom_addr)",
    ]
    for r in range(96):
        c = POT3_VAL_TO_CODE[int(W2_int[r, k])]
        if c != 0:
            lines.append(f"      7'd{r:2d}: rom_code = 3'd{c};")
    lines += [
        "      default: rom_code = 3'd0;",
        "    endcase",
        "  end",
        "  neat_pot3_nrn u_nrn (",
        "    .mac_clk(mac_clk), .reset(reset), .rom_en(rom_en), .mac_en(mac_en),",
        "    .rom_code(rom_code), .d_sign(d_sign), .d_mag(d_mag), .acc(acc)",
        "  );",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def emit_trunks(W1_int, W2_int):
    """Emit 96 L1 + 48 L2 atomic persistent delta PoT3 neurons and two clean wrappers."""
    N_in1, H1 = W1_int.shape
    N_in2, H2 = W2_int.shape
    assert N_in1 == 80 and H1 == 96 and N_in2 == 96 and H2 == 48, (
        f"Expected (80,96)/(96,48), got {W1_int.shape}/{W2_int.shape}"
    )
    chunks = []
    for k in range(96):
        chunks.append(emit_l1_nrn(k, W1_int))
    for k in range(48):
        chunks.append(emit_l2_nrn(k, W2_int))

    l1_wrap = [
        "module neat_trunk_l1 (",
        "  input  wire              mac_clk,",
        "  input  wire              reset,",
        "  input  wire              rom_en,",
        "  input  wire              mac_en,",
        "  input  wire [6:0]        rom_addr,",
        "  input  wire              d_sign,",
        "  input  wire [7:0]        d_mag,",
        "  output wire [96*16-1:0]  acc_flat",
        ");",
    ]
    for k in range(96):
        l1_wrap.append(
            f"  neat_l1_nrn_{k} u_n{k} (.mac_clk(mac_clk), .reset(reset), .rom_en(rom_en), .mac_en(mac_en), "
            f".rom_addr(rom_addr), .d_sign(d_sign), .d_mag(d_mag), .acc(acc_flat[{16*k+15}:{16*k}]));"
        )
    l1_wrap += ["endmodule", ""]
    chunks.append("\n".join(l1_wrap))

    l2_wrap = [
        "module neat_trunk_l2 (",
        "  input  wire              mac_clk,",
        "  input  wire              reset,",
        "  input  wire              rom_en,",
        "  input  wire              mac_en,",
        "  input  wire [6:0]        rom_addr,",
        "  input  wire              d_sign,",
        "  input  wire [7:0]        d_mag,",
        "  output wire [48*16-1:0]  acc_flat",
        ");",
    ]
    for k in range(48):
        l2_wrap.append(
            f"  neat_l2_nrn_{k} u_n{k} (.mac_clk(mac_clk), .reset(reset), .rom_en(rom_en), .mac_en(mac_en), "
            f".rom_addr(rom_addr), .d_sign(d_sign), .d_mag(d_mag), .acc(acc_flat[{16*k+15}:{16*k}]));"
        )
    l2_wrap += ["endmodule", ""]
    chunks.append("\n".join(l2_wrap))
    return "\n".join(chunks)


def write_neat_config_vh(path, H1, H2, ks, qs, rk3=3, rk5=5, khp=11):
    txt = (
        f"`define NEAT_H1  {H1}\n"
        f"`define NEAT_H2  {H2}\n"
        f"`define NEAT_K0  {ks[0]}\n"
        f"`define NEAT_K1  {ks[1]}\n"
        f"`define NEAT_K2  {ks[2]}\n"
        f"`define NEAT_K3  {ks[3]}\n"
        f"`define NEAT_K4  {ks[4]}\n"
        f"`define NEAT_Q0  {qs[0]}\n"
        f"`define NEAT_Q1  {qs[1]}\n"
        f"`define NEAT_Q2  {qs[2]}\n"
        f"`define NEAT_Q3  {qs[3]}\n"
        f"`define NEAT_RK3 {rk3}\n"
        f"`define NEAT_RK5 {rk5}\n"
        f"`define NEAT_KHP {khp}\n"
    )
    Path(path).write_text(txt)


def write_neat_weights_vh(path, W1_int, W2_int):
    s = emit_trunks(W1_int, W2_int)
    Path(path).write_text("// Auto-generated lossless delta-event PoT3 ROM+MAC units\n" + s)


def write_neat_weights_hex(path, Win_int, Wd0_int, Wd3_int, Wd5_int, Wb_int):
    """Write session configuration image in exact RTL memory map:
      0x0000..0x017F : 384 words of Win[96][20] signed 6-bit (5 weights/word)
      0x0180..0x01C7 :  72 readout words (6 rows x 12 words/row, 4 signed bytes/word)
      0x0200..0x0227 :  40 skip words (20 words x, 20 words y, 4 signed bytes/word)
    """
    lines = []
    for c in range(96):
        for g in range(4):
            word = 0
            for t in range(5):
                v = int(Win_int[c, 5 * g + t]) & 0x3F
                word |= v << (6 * t)
            lines.append(f"@{4*c+g:04x} {word:08x}")

    H2 = Wd0_int.shape[0]
    assert H2 % 4 == 0
    rows = [Wd0_int[:, 0], Wd0_int[:, 1], Wd3_int[:, 0], Wd3_int[:, 1], Wd5_int[:, 0], Wd5_int[:, 1]]
    addr = 0x180
    for row in rows:
        for w in range(H2 // 4):
            word = 0
            for b in range(4):
                word |= (int(row[4 * w + b]) & 0xFF) << (8 * b)
            lines.append(f"@{addr:04x} {word:08x}")
            addr += 1

    addr = 0x0200
    for ax in range(2):
        for w in range(20):
            word = 0
            for b in range(4):
                word |= (int(Wb_int[4 * w + b, ax]) & 0xFF) << (8 * b)
            lines.append(f"@{addr:04x} {word:08x}")
            addr += 1

    Path(path).write_text("\n".join(lines) + "\n")


def ref_sim_scalar(spikes_u8, Win_int, W1_int, W2_int, Wd0_int, Wd3_int, Wd5_int, Wb_int,
                   ks, qs, rk3=3, rk5=5, khp=11):
    """Bit-exact scalar Python reference matching rtl/neat_decoder.v."""
    T = spikes_u8.shape[0]
    P = 20; D = 80; H1 = W1_int.shape[1]; H2 = W2_int.shape[1]
    S = np.zeros((5, P), dtype=np.int64)
    R = np.zeros((5, P), dtype=np.int64)
    l3 = [0, 0]; r3 = [0, 0]
    l5 = [0, 0]; r5 = [0, 0]
    lh = [0, 0]; rh = [0, 0]
    out = np.zeros((T, 2), dtype=np.int64)

    for t in range(T):
        acc = [0] * P
        for c in np.flatnonzero(spikes_u8[t]):
            for p in range(P):
                acc[p] = sat_signed(acc[p] + int(Win_int[c, p]), 18)

        feat = [0] * D
        for p in range(P):
            xp = sat_signed(acc[p] << 8, 20)
            d = xp - int(S[0, p]) + int(R[0, p]); st = d >> ks[0]
            R[0, p] = d - (st << ks[0]); S[0, p] = sat_signed(int(S[0, p]) + st, 20)
            feat[0 * P + p] = sat_signed(round_away(int(S[0, p]), qs[0]), 8)
            d = int(S[0, p]) - int(S[1, p]) + int(R[1, p]); st = d >> ks[1]
            R[1, p] = d - (st << ks[1]); S[1, p] = sat_signed(int(S[1, p]) + st, 20)
            feat[1 * P + p] = sat_signed(round_away(int(S[1, p]), qs[1]), 8)
            d = int(S[1, p]) - int(S[2, p]) + int(R[2, p]); st = d >> ks[2]
            R[2, p] = d - (st << ks[2]); S[2, p] = sat_signed(int(S[2, p]) + st, 20)
            d = int(S[2, p]) - int(S[3, p]) + int(R[3, p]); st = d >> ks[3]
            R[3, p] = d - (st << ks[3]); S[3, p] = sat_signed(int(S[3, p]) + st, 20)
            feat[2 * P + p] = sat_signed(round_away(int(S[3, p]), qs[2]), 8)
            d = xp - int(S[4, p]) + int(R[4, p]); st = d >> ks[4]
            R[4, p] = d - (st << ks[4]); S[4, p] = sat_signed(int(S[4, p]) + st, 20)
            feat[3 * P + p] = sat_signed(round_away(int(S[4, p]), qs[3]), 8)

        h1 = [0] * H1
        for o in range(H1):
            a = 0
            for i in range(D):
                if feat[i] != 0:
                    a = sat_signed(a + feat[i] * int(W1_int[i, o]), 18)
            h1[o] = 0 if a <= 0 else min(127, round_away(a, 4))

        h2 = [0] * H2
        for o in range(H2):
            a = 0
            for i in range(H1):
                if h1[i] != 0:
                    a = sat_signed(a + h1[i] * int(W2_int[i, o]), 18)
            h2[o] = 0 if a <= 0 else min(127, round_away(a, 4))

        d0 = [0, 0]; d3 = [0, 0]; d5 = [0, 0]; bb = [0, 0]
        for i in range(H2):
            if h2[i] != 0:
                for ax in range(2):
                    d0[ax] = sat_signed(d0[ax] + h2[i] * int(Wd0_int[i, ax]), 24)
                    d3[ax] = sat_signed(d3[ax] + h2[i] * int(Wd3_int[i, ax]), 24)
                    d5[ax] = sat_signed(d5[ax] + h2[i] * int(Wd5_int[i, ax]), 24)
        for i in range(D):
            if feat[i] != 0:
                for ax in range(2):
                    bb[ax] = sat_signed(bb[ax] + feat[i] * int(Wb_int[i, ax]), 24)

        for ax in range(2):
            dd3 = d3[ax] - l3[ax] + r3[ax]; s3 = dd3 >> rk3; r3[ax] = dd3 - (s3 << rk3); l3[ax] = sat_signed(l3[ax] + s3, 24)
            dd5 = d5[ax] - l5[ax] + r5[ax]; s5 = dd5 >> rk5; r5[ax] = dd5 - (s5 << rk5); l5[ax] = sat_signed(l5[ax] + s5, 24)
            tot = sat_signed(d0[ax] + l3[ax] + l5[ax] + bb[ax], 24)
            if khp > 0:
                ddh = tot - lh[ax] + rh[ax]; sh = ddh >> khp; rh[ax] = ddh - (sh << khp); lh[ax] = sat_signed(lh[ax] + sh, 24)
                out[t, ax] = sat_signed(tot - lh[ax], 24)
            else:
                out[t, ax] = tot
    return out
