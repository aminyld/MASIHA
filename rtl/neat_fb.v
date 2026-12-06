`timescale 1ns/1ps
`include "neat_config.vh"       // generated: NEAT_FB_H1, NEAT_FB_H2, NEAT_FB_S0, NEAT_FB_S3, NEAT_FB_S5, NEAT_FB_KHP, NEAT_FB_DB0..3
// neat_fb: the filter-bank part of the hybrid decoder. A filter bank before a small network with power-of-two
// weights (96 -> 20 sums -> 80 filter features -> 96 -> 48, ReLU), with its own read-out and high-pass.
//
// Where it comes from. The circuit is rtl/hyb_fb.v of smallwave's entry SNN-FB (Apache-2.0): the filter channel
// (neat_fb_ch), the neuron (neat_fb_nrn), the change-only updates of the two layers through one pending mask, the
// registered one-hot row codes, the sign-magnitude broadcast and the read-out products are theirs, unchanged but for
// the names. smallwave credit J.d'Arc's GamAM-MLP (Apache-2.0) for the filter bank before a power-of-two network and
// for the change-only updates. The adder of the neuron (neat_fb_nrn_cone, a netlist of 118 cells under NEAT_SYNTH)
// is the one of Akshobhya's entry "SNN-FB, lower power" (Apache-2.0), also unchanged but for the names. Ours:
//   * the input matrix is loaded per session (4 bits per weight, 80 bits per input channel, in flip-flops behind one
//     clock gate per channel) and read through a multiplexer by the event's channel; theirs is fixed logic, the same
//     for the three sessions. The network that runs here is the one of pipeline/fb_train.py, which has one input
//     matrix per session;
//   * the module is a decoder part of its own, with the interface of rtl/neat_snn.v: it takes the configuration
//     words of its address range, accepts an event only when the other part accepts it too (ev_ok), keeps its own
//     core clock gate and clock request, and ends a bin with one out_valid cycle;
//   * its read-out has its own high-pass, so that rtl/neat_decoder.v can add the outputs of the two parts;
//   * a dead-band on the features of the two fast filter stages: a change of one step is not sent to layer 1, it
//     waits until the feature has moved two steps from the value layer 1 holds (DB0..DB3 below). Theirs sends
//     every change.
// The integer model is pipeline/fbs_int.py.
//
// Per bin (all integer):
//   events:  acc[c] += Win[ch][c]                     (in the cycle after the event is taken)
//   tick:    one cycle: every stage i of every channel: z += in - (z >>> K); S = z >>> K
//            (stage 0 and the slow stage 4 take x = acc << XS; stage i takes the new S of stage i-1); acc = 0
//            features f = sat8(round(S >> m)) of stages 0, 1, 3 and 4  -> 4 P features, index q * P + c
//   L1:      for every feature that is sent (|f - ft| >= its block's dead-band; ft: the value last sent):
//            a1[k] += W1[j][k] * (f[j] - ft[j]); then ft[j] = f[j]
//   L2:      h1 = clamp((a1 + 8) >> 4, 0, 127); for every h1 that changed: a2 += W2 * dh1; then h1o = h1
//   out:     h2 likewise; for every changed h2: u[t][axis] += w_ro[t][k][axis] * dh2  (t = taps 0, 3, 5)
//            Z3 += u3 - (Z3>>>3), Z5 += u5 - (Z5>>>5);  y = (u0>>>S0) + (Z3>>>S3) + (Z5>>>S5)
//            out = y - (lp >>> HP);  lp += out          (in the out_valid cycle)
// Cycles per bin: 6 and one for every sent feature, changed h1 and changed h2 (27 to 33 on the test data).
//
// Configuration (cfg_ready is always 1): word 3 r + w (r = 0..95, w = 0..2) holds the weights 8 w .. 8 w + 7 of
// input channel r, 4 bits each, the first in the lowest bits (word 2 holds four weights); then 72 words with the
// read-out bytes: byte 6 k + t of neuron k, t = w0x, w0y, w3x, w3y, w5x, w5y, the first byte in the lowest bits.
`ifdef NEAT_SYNTH
  `define NEAT_FB_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_FB_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
// The adder cone of a persistent PoT neuron as one combinational module: the next accumulator value, d = acc + (+-)(mag << {0,1,2})
// (two's complement: the term xor'ed with neg, plus neg), zero in reset.
// In simulation it is the code at the end of this module. Under NEAT_SYNTH, for the shipped neurons (16-bit accumulator, 8-bit
// change), it is the same logic as a netlist of 118 sky130 drive-1 cells, found by a search over ABC scripts and proved
// equal to the code for every input by SAT (pipeline/cells/ of Akshobhya's repository). Any other geometry falls back to the code.
module neat_fb_nrn_cone #(parameter integer AW = 16, parameter integer DB = 8) (
  input  wire [AW-1:0] acc,
  input  wire [2:0]    code,     // {sign, mag}: mag 0 -> 0, 1 -> x1, 2 -> x2, 3 -> x4
  input  wire          d_sign,
  input  wire [DB-1:0] d_mag,
  input  wire          reset,
  output wire [AW-1:0] d
);
  generate
`ifdef NEAT_SYNTH
    if (AW == 16 && DB == 8) begin : g_net   // 118 cells
      wire n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15, n16, n17, n18, n19, n20, n21, n22,
           n23, n24, n25, n26, n27, n28, n29, n30, n31, n32, n33, n34, n35, n36, n37, n38, n39, n40, n41, n42, n43,
           n44, n45, n46, n47, n48, n49, n50, n51, n52, n53, n54, n55, n56, n57, n58, n59, n60, n61, n62, n63, n64,
           n65, n66, n67, n68, n69, n70, n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84, n85,
           n86, n87, n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98, n99, n100, n101;
      sky130_fd_sc_hd__inv_1 c0 (.A(reset), .Y(n0));
      sky130_fd_sc_hd__inv_1 c1 (.A(code[1]), .Y(n1));
      sky130_fd_sc_hd__inv_1 c2 (.A(code[0]), .Y(n2));
      sky130_fd_sc_hd__inv_1 c3 (.A(acc[9]), .Y(n3));
      sky130_fd_sc_hd__inv_1 c4 (.A(acc[12]), .Y(n4));
      sky130_fd_sc_hd__inv_1 c5 (.A(acc[14]), .Y(n5));
      sky130_fd_sc_hd__nor2_1 c6 (.A(code[1]), .B(n2), .Y(n6));
      sky130_fd_sc_hd__nand2_1 c7 (.A(d_mag[0]), .B(n6), .Y(n7));
      sky130_fd_sc_hd__nor2_1 c8 (.A(acc[0]), .B(n7), .Y(n8));
      sky130_fd_sc_hd__a21oi_1 c9 (.A1(acc[0]), .A2(n7), .B1(n8), .Y(n9));
      sky130_fd_sc_hd__nor2_1 c10 (.A(reset), .B(n9), .Y(d[0]));
      sky130_fd_sc_hd__nor2_1 c11 (.A(d_sign), .B(code[2]), .Y(n10));
      sky130_fd_sc_hd__a21oi_1 c12 (.A1(d_sign), .A2(code[2]), .B1(n10), .Y(n11));
      sky130_fd_sc_hd__inv_1 c13 (.A(n11), .Y(n12));
      sky130_fd_sc_hd__a21oi_1 c14 (.A1(n7), .A2(n12), .B1(n8), .Y(n13));
      sky130_fd_sc_hd__nor2_1 c15 (.A(acc[1]), .B(n13), .Y(n14));
      sky130_fd_sc_hd__a21oi_1 c16 (.A1(acc[1]), .A2(n13), .B1(n14), .Y(n15));
      sky130_fd_sc_hd__nor2_1 c17 (.A(n1), .B(code[0]), .Y(n16));
      sky130_fd_sc_hd__a22oi_1 c18 (.A1(d_mag[0]), .A2(n16), .B1(d_mag[1]), .B2(n6), .Y(n17));
      sky130_fd_sc_hd__nand2_1 c19 (.A(n12), .B(n17), .Y(n18));
      sky130_fd_sc_hd__o21ai_1 c20 (.A1(n12), .A2(n17), .B1(n18), .Y(n19));
      sky130_fd_sc_hd__nand2_1 c21 (.A(n15), .B(n19), .Y(n20));
      sky130_fd_sc_hd__o21a_1 c22 (.A1(n15), .A2(n19), .B1(n20), .X(n21));
      sky130_fd_sc_hd__nor2_1 c23 (.A(reset), .B(n21), .Y(d[1]));
      sky130_fd_sc_hd__nor2_1 c24 (.A(n1), .B(n2), .Y(n22));
      sky130_fd_sc_hd__a222oi_1 c25 (.A1(d_mag[2]), .A2(n6), .B1(d_mag[1]), .B2(n16), .C1(d_mag[0]), .C2(n22), .Y(n23));
      sky130_fd_sc_hd__nor2_1 c26 (.A(n12), .B(n23), .Y(n24));
      sky130_fd_sc_hd__a21oi_1 c27 (.A1(n12), .A2(n23), .B1(n24), .Y(n25));
      sky130_fd_sc_hd__nand2_1 c28 (.A(acc[2]), .B(n25), .Y(n26));
      sky130_fd_sc_hd__o21ai_1 c29 (.A1(acc[2]), .A2(n25), .B1(n26), .Y(n27));
      sky130_fd_sc_hd__o21ai_1 c30 (.A1(acc[1]), .A2(n13), .B1(n20), .Y(n28));
      sky130_fd_sc_hd__nor2_1 c31 (.A(n27), .B(n28), .Y(n29));
      sky130_fd_sc_hd__a211oi_1 c32 (.A1(n27), .A2(n28), .B1(reset), .C1(n29), .Y(d[2]));
      sky130_fd_sc_hd__a222oi_1 c33 (.A1(d_mag[3]), .A2(n6), .B1(d_mag[2]), .B2(n16), .C1(d_mag[1]), .C2(n22), .Y(n30));
      sky130_fd_sc_hd__nor2_1 c34 (.A(n12), .B(n30), .Y(n31));
      sky130_fd_sc_hd__a21oi_1 c35 (.A1(n12), .A2(n30), .B1(n31), .Y(n32));
      sky130_fd_sc_hd__nand2_1 c36 (.A(acc[3]), .B(n32), .Y(n33));
      sky130_fd_sc_hd__o21ai_1 c37 (.A1(acc[3]), .A2(n32), .B1(n33), .Y(n34));
      sky130_fd_sc_hd__a21oi_1 c38 (.A1(acc[2]), .A2(n25), .B1(n29), .Y(n35));
      sky130_fd_sc_hd__nor2_1 c39 (.A(n34), .B(n35), .Y(n36));
      sky130_fd_sc_hd__a211oi_1 c40 (.A1(n34), .A2(n35), .B1(reset), .C1(n36), .Y(d[3]));
      sky130_fd_sc_hd__a222oi_1 c41 (.A1(d_mag[4]), .A2(n6), .B1(d_mag[3]), .B2(n16), .C1(d_mag[2]), .C2(n22), .Y(n37));
      sky130_fd_sc_hd__nor2_1 c42 (.A(n12), .B(n37), .Y(n38));
      sky130_fd_sc_hd__a21oi_1 c43 (.A1(n12), .A2(n37), .B1(n38), .Y(n39));
      sky130_fd_sc_hd__nand2_1 c44 (.A(acc[4]), .B(n39), .Y(n40));
      sky130_fd_sc_hd__o21ai_1 c45 (.A1(acc[4]), .A2(n39), .B1(n40), .Y(n41));
      sky130_fd_sc_hd__a21oi_1 c46 (.A1(acc[3]), .A2(n32), .B1(n36), .Y(n42));
      sky130_fd_sc_hd__nor2_1 c47 (.A(n41), .B(n42), .Y(n43));
      sky130_fd_sc_hd__a211oi_1 c48 (.A1(n41), .A2(n42), .B1(reset), .C1(n43), .Y(d[4]));
      sky130_fd_sc_hd__a222oi_1 c49 (.A1(d_mag[5]), .A2(n6), .B1(d_mag[4]), .B2(n16), .C1(d_mag[3]), .C2(n22), .Y(n44));
      sky130_fd_sc_hd__nor2_1 c50 (.A(n12), .B(n44), .Y(n45));
      sky130_fd_sc_hd__a21oi_1 c51 (.A1(n12), .A2(n44), .B1(n45), .Y(n46));
      sky130_fd_sc_hd__nand2_1 c52 (.A(acc[5]), .B(n46), .Y(n47));
      sky130_fd_sc_hd__o21ai_1 c53 (.A1(acc[5]), .A2(n46), .B1(n47), .Y(n48));
      sky130_fd_sc_hd__a21oi_1 c54 (.A1(acc[4]), .A2(n39), .B1(n43), .Y(n49));
      sky130_fd_sc_hd__nor2_1 c55 (.A(n48), .B(n49), .Y(n50));
      sky130_fd_sc_hd__a211oi_1 c56 (.A1(n48), .A2(n49), .B1(reset), .C1(n50), .Y(d[5]));
      sky130_fd_sc_hd__a222oi_1 c57 (.A1(d_mag[6]), .A2(n6), .B1(d_mag[5]), .B2(n16), .C1(d_mag[4]), .C2(n22), .Y(n51));
      sky130_fd_sc_hd__nor2_1 c58 (.A(n12), .B(n51), .Y(n52));
      sky130_fd_sc_hd__a21oi_1 c59 (.A1(n12), .A2(n51), .B1(n52), .Y(n53));
      sky130_fd_sc_hd__nand2_1 c60 (.A(acc[6]), .B(n53), .Y(n54));
      sky130_fd_sc_hd__o21ai_1 c61 (.A1(acc[6]), .A2(n53), .B1(n54), .Y(n55));
      sky130_fd_sc_hd__a21oi_1 c62 (.A1(acc[5]), .A2(n46), .B1(n50), .Y(n56));
      sky130_fd_sc_hd__nor2_1 c63 (.A(n55), .B(n56), .Y(n57));
      sky130_fd_sc_hd__a211oi_1 c64 (.A1(n55), .A2(n56), .B1(reset), .C1(n57), .Y(d[6]));
      sky130_fd_sc_hd__a222oi_1 c65 (.A1(d_mag[7]), .A2(n6), .B1(d_mag[6]), .B2(n16), .C1(d_mag[5]), .C2(n22), .Y(n58));
      sky130_fd_sc_hd__nor2_1 c66 (.A(n12), .B(n58), .Y(n59));
      sky130_fd_sc_hd__a21oi_1 c67 (.A1(n12), .A2(n58), .B1(n59), .Y(n60));
      sky130_fd_sc_hd__nand2_1 c68 (.A(acc[7]), .B(n60), .Y(n61));
      sky130_fd_sc_hd__o21ai_1 c69 (.A1(acc[7]), .A2(n60), .B1(n61), .Y(n62));
      sky130_fd_sc_hd__a21oi_1 c70 (.A1(acc[6]), .A2(n53), .B1(n57), .Y(n63));
      sky130_fd_sc_hd__nor2_1 c71 (.A(n62), .B(n63), .Y(n64));
      sky130_fd_sc_hd__a211oi_1 c72 (.A1(n62), .A2(n63), .B1(reset), .C1(n64), .Y(d[7]));
      sky130_fd_sc_hd__a22oi_1 c73 (.A1(d_mag[7]), .A2(n16), .B1(d_mag[6]), .B2(n22), .Y(n65));
      sky130_fd_sc_hd__nor2_1 c74 (.A(n12), .B(n65), .Y(n66));
      sky130_fd_sc_hd__a21oi_1 c75 (.A1(n12), .A2(n65), .B1(n66), .Y(n67));
      sky130_fd_sc_hd__nand2_1 c76 (.A(acc[8]), .B(n67), .Y(n68));
      sky130_fd_sc_hd__o21ai_1 c77 (.A1(acc[8]), .A2(n67), .B1(n68), .Y(n69));
      sky130_fd_sc_hd__a21oi_1 c78 (.A1(acc[7]), .A2(n60), .B1(n64), .Y(n70));
      sky130_fd_sc_hd__nor2_1 c79 (.A(n69), .B(n70), .Y(n71));
      sky130_fd_sc_hd__a211oi_1 c80 (.A1(n69), .A2(n70), .B1(reset), .C1(n71), .Y(d[8]));
      sky130_fd_sc_hd__nand2_1 c81 (.A(d_mag[7]), .B(n22), .Y(n72));
      sky130_fd_sc_hd__nor2_1 c82 (.A(n11), .B(n72), .Y(n73));
      sky130_fd_sc_hd__a21oi_1 c83 (.A1(n11), .A2(n72), .B1(n73), .Y(n74));
      sky130_fd_sc_hd__nand2_1 c84 (.A(n3), .B(n74), .Y(n75));
      sky130_fd_sc_hd__o21ai_1 c85 (.A1(n3), .A2(n74), .B1(n75), .Y(n76));
      sky130_fd_sc_hd__o21ai_1 c86 (.A1(n69), .A2(n70), .B1(n68), .Y(n77));
      sky130_fd_sc_hd__nor2_1 c87 (.A(n76), .B(n77), .Y(n78));
      sky130_fd_sc_hd__a21oi_1 c88 (.A1(n76), .A2(n77), .B1(n78), .Y(n79));
      sky130_fd_sc_hd__nor2_1 c89 (.A(reset), .B(n79), .Y(d[9]));
      sky130_fd_sc_hd__nand2_1 c90 (.A(acc[10]), .B(n12), .Y(n80));
      sky130_fd_sc_hd__o21ai_1 c91 (.A1(acc[10]), .A2(n12), .B1(n80), .Y(n81));
      sky130_fd_sc_hd__a21oi_1 c92 (.A1(n3), .A2(n74), .B1(n78), .Y(n82));
      sky130_fd_sc_hd__inv_1 c93 (.A(n82), .Y(n83));
      sky130_fd_sc_hd__nor2_1 c94 (.A(n81), .B(n82), .Y(n84));
      sky130_fd_sc_hd__a211oi_1 c95 (.A1(n81), .A2(n82), .B1(reset), .C1(n84), .Y(d[10]));
      sky130_fd_sc_hd__or3_1 c96 (.A(acc[10]), .B(n12), .C(n82), .X(n85));
      sky130_fd_sc_hd__o21ai_1 c97 (.A1(n80), .A2(n83), .B1(n85), .Y(n86));
      sky130_fd_sc_hd__o21ai_1 c98 (.A1(acc[11]), .A2(n86), .B1(n0), .Y(n87));
      sky130_fd_sc_hd__a21oi_1 c99 (.A1(acc[11]), .A2(n86), .B1(n87), .Y(d[11]));
      sky130_fd_sc_hd__nor2_1 c100 (.A(acc[11]), .B(n85), .Y(n88));
      sky130_fd_sc_hd__nand4_1 c101 (.A(acc[10]), .B(n12), .C(n82), .D(acc[11]), .Y(n89));
      sky130_fd_sc_hd__nand2_1 c102 (.A(n4), .B(n88), .Y(n90));
      sky130_fd_sc_hd__o211a_1 c103 (.A1(n4), .A2(n88), .B1(n89), .C1(n90), .X(n91));
      sky130_fd_sc_hd__nor2_1 c104 (.A(n4), .B(n89), .Y(n92));
      sky130_fd_sc_hd__inv_1 c105 (.A(n92), .Y(n93));
      sky130_fd_sc_hd__nor3_1 c106 (.A(reset), .B(n92), .C(n91), .Y(d[12]));
      sky130_fd_sc_hd__nand2_1 c107 (.A(n90), .B(n93), .Y(n94));
      sky130_fd_sc_hd__o21ai_1 c108 (.A1(acc[13]), .A2(n94), .B1(n0), .Y(n95));
      sky130_fd_sc_hd__a21oi_1 c109 (.A1(acc[13]), .A2(n94), .B1(n95), .Y(d[13]));
      sky130_fd_sc_hd__nor2b_1 c110 (.A(n93), .B_N(acc[13]), .Y(n96));
      sky130_fd_sc_hd__nor2_1 c111 (.A(acc[13]), .B(n90), .Y(n97));
      sky130_fd_sc_hd__nor2_1 c112 (.A(n96), .B(n97), .Y(n98));
      sky130_fd_sc_hd__nor2_1 c113 (.A(n5), .B(n98), .Y(n99));
      sky130_fd_sc_hd__a211oi_1 c114 (.A1(n5), .A2(n98), .B1(reset), .C1(n99), .Y(d[14]));
      sky130_fd_sc_hd__o22a_1 c115 (.A1(acc[14]), .A2(n97), .B1(n5), .B2(n96), .X(n100));
      sky130_fd_sc_hd__o21ai_1 c116 (.A1(acc[15]), .A2(n100), .B1(n0), .Y(n101));
      sky130_fd_sc_hd__a21oi_1 c117 (.A1(acc[15]), .A2(n100), .B1(n101), .Y(d[15]));
    end else begin : g_rtl
`else
    if (1) begin : g_rtl
`endif
      wire s1 = ~code[1] &  code[0], s2 = code[1] & ~code[0], s4 = code[1] & code[0];
      wire neg = (code[1] | code[0]) & (code[2] ^ d_sign);
      wire [DB+1:0] m = ({DB+2{s1}} & {2'b00, d_mag}) | ({DB+2{s2}} & {1'b0, d_mag, 1'b0}) | ({DB+2{s4}} & {d_mag, 2'b00});
      wire [AW-1:0] t = {{(AW-DB-2){1'b0}}, m} ^ {AW{neg}};
      assign d = reset ? {AW{1'b0}} : acc + t + {{(AW-1){1'b0}}, neg};
    end
  endgenerate
endmodule

// one persistent PoT neuron: acc += (+-)(mag << {0,1,2}) or nothing
(* keep_hierarchy *)
module neat_fb_nrn #(parameter integer AW = 16, parameter integer DB = 8) (
  input  wire                 clk,      // gated: pulses only in add cycles of this layer
  input  wire                 reset,
  input  wire [2:0]           code,     // {sign, mag}: mag 0 -> 0, 1 -> x1, 2 -> x2, 3 -> x4
  input  wire                 d_sign,
  input  wire [DB-1:0]        d_mag,
  output reg  [AW-1:0]        acc       // two's complement; declared unsigned: this module is kept in the netlist, and
                                        // the timing tool's netlist reader does not accept signed ports
);
  wire [AW-1:0] d;
  neat_fb_nrn_cone #(.AW(AW), .DB(DB)) u_c (.acc(acc), .code(code), .d_sign(d_sign), .d_mag(d_mag), .reset(reset), .d(d));
  always @(posedge clk) acc <= d;
endmodule

// one channel of the filter bank: 4 cascaded leaky stages + 1 slow stage, all in one cycle; 4 features out.
// Each stage in "gain form" (as in pipeline/intfb.py): z += in - (z >>> K); S = z >>> K (z holds S and its remainder,
// so the small inputs are not lost). Stage 0 and the slow stage 4 take x << XS, stage i the new S of stage i-1.
// Features f = sat8((S + 2^(m-1)) >>> m), m = XS - 8 + Q, from stages 0, 1, 3, 4. No saturation inside (widths from
// the measured ranges).
(* keep_hierarchy *)
module neat_fb_ch #(
  parameter integer AIB = 13, SB = 16, XS = 8, FB = 8,
  parameter integer K0 = 3, K1 = 4, K2 = 5, K3 = 6, K4 = 8,
  parameter integer Q0 = 8, Q1 = 7, Q2 = 7, Q3 = 6
)(
  input  wire                  clk,     // gated: one pulse per bin
  input  wire                  reset,
  input  wire [AIB-1:0]        x,       // the bin's projected input, two's complement (0 outside the filter cycle);
                                        // declared unsigned for the same reason as acc above, read with $signed below
  output wire [4*FB-1:0]       f        // {LP, G3, G1, G0}
);
  reg  signed [SB+K0-1:0] z0; reg signed [SB+K1-1:0] z1; reg signed [SB+K2-1:0] z2;
  reg  signed [SB+K3-1:0] z3; reg signed [SB+K4-1:0] z4;
  wire signed [SB+K4-1:0] X = $signed(x) <<< XS;
  wire signed [SB-1:0] s0 = z0[SB+K0-1:K0], s1 = z1[SB+K1-1:K1], s2 = z2[SB+K2-1:K2], s3 = z3[SB+K3-1:K3],
                       s4 = z4[SB+K4-1:K4];
  wire signed [SB+K0-1:0] n0 = z0 + X  - s0;
  wire signed [SB+K1-1:0] n1 = z1 + $signed(n0[SB+K0-1:K0]) - s1;
  wire signed [SB+K2-1:0] n2 = z2 + $signed(n1[SB+K1-1:K1]) - s2;
  wire signed [SB+K3-1:0] n3 = z3 + $signed(n2[SB+K2-1:K2]) - s3;
  wire signed [SB+K4-1:0] n4 = z4 + X  - s4;
  always @(posedge clk) begin
    if (reset) begin z0 <= 0; z1 <= 0; z2 <= 0; z3 <= 0; z4 <= 0; end
    else begin z0 <= n0; z1 <= n1; z2 <= n2; z3 <= n3; z4 <= n4; end
  end
  function automatic [FB-1:0] q8;                     // sat_FB((s + 2^(m-1)) >>> m)
    input signed [SB-1:0] s; input integer m;
    reg signed [31:0] t;
    begin
      t = (s + (1 <<< (m - 1))) >>> m;
      if (t > (1 <<< (FB - 1)) - 1) q8 = (1 <<< (FB - 1)) - 1;
      else if (t < -(1 <<< (FB - 1))) q8 = -(1 <<< (FB - 1));
      else q8 = t[FB-1:0];
    end
  endfunction
  assign f = {q8(s4, XS - 8 + Q3), q8(s3, XS - 8 + Q2), q8(s1, XS - 8 + Q1), q8(s0, XS - 8 + Q0)};
endmodule

module neat_fb #(
  parameter integer NIN = 96, P = 20, H1 = `NEAT_FB_H1, H2 = `NEAT_FB_H2,
  parameter integer WB = 4,                           // bits of a weight of the input matrix
  parameter integer AIB = 13, SB = 16, XS = 8, FB = 8,
  parameter integer AW1 = 16, AW2 = 16, HS = 4, HB = 7,
  parameter integer UB = 24, RK3 = 3, RK5 = 5,
  parameter integer S0 = `NEAT_FB_S0, S3 = `NEAT_FB_S3, S5 = `NEAT_FB_S5,
  parameter integer HP = `NEAT_FB_KHP,                // output high-pass shift (0: none)
  parameter integer DB0 = `NEAT_FB_DB0, DB1 = `NEAT_FB_DB1,   // dead-bands of the feature blocks G0, G1, G3, LP:
  parameter integer DB2 = `NEAT_FB_DB2, DB3 = `NEAT_FB_DB3    // the smallest change of a feature that is sent to layer 1
)(
  input  wire        clk,
  input  wire        reset,       // synchronous, active high
  input  wire        cfg_valid,
  output wire        cfg_ready,
  input  wire [15:0] cfg_addr,
  input  wire [31:0] cfg_data,
  input  wire        ev_valid,
  input  wire        ev_ok,       // the other part of the decoder is ready for the event too
  output wire        ev_ready,
  input  wire [6:0]  ev_ch,       // 0..95
  input  wire        tick,        // one-cycle pulse after the last event of the bin
  output wire        out_valid,   // one cycle per bin
  output wire [31:0] out_x,
  output wire [31:0] out_y,
  output wire        clk_req      // 0: the clock may be stopped
);
  localparam integer F = 4 * P;                       // features
  localparam integer NA1 = (F + 15) / 16, NA2 = (H1 + 15) / 16, NAI = (NIN + 15) / 16;
  localparam integer WPR = (P * WB + 31) / 32;        // configuration words per row of the input matrix
  localparam integer NWI = NIN * WPR;                 // words of the input matrix
  localparam integer NRO = (48 * H2 + 31) / 32;       // words of the read-out bytes
  localparam integer NCW = NWI + NRO;
  localparam integer YB = UB + RK5;                   // bits of the output before the high-pass
  localparam [2:0] F_IDLE = 0, F_FILT = 1, F_LD1 = 2, F_RUN1 = 3, F_CM1 = 4, F_RUN2 = 5, F_CM2 = 6, F_RUN3 = 7;
  reg  [2:0] st;                                      // written on core_clk
  reg        f_out;                                   // the output cycle (Z3, Z5, commit of h2)
  reg        done_q;                                  // the out_valid cycle (high-pass)
  reg        rq_in, rq1, rq2, rq3;                    // a row / product is added at the next edge

  // ------------------------------------------------ always-on domain (clk), as in rtl/neat_snn.v
  reg        en_r, tick_r;                            // the two registers on the ungated clock
  wire       en_q, tick_q;                            // the same a few ns later (hold, rtl/neat_hold.v)
  neat_hold u_h_en   (.a(en_r),   .y(en_q));
  neat_hold u_h_tick (.a(tick_r), .y(tick_q));
  wire       idle      = (st == F_IDLE) & ~f_out & ~done_q;
  wire       tick_now  = tick | tick_q;
  wire       start     = idle & tick_now;             // the core takes the tick at this clock edge, if it is clocked
  wire       tick_take = start & en_q;
  wire       en_d = reset | ev_valid | tick | tick_q | ~idle | rq_in;
  always @(posedge clk) begin
    en_r <= en_d;
    if (reset) tick_r <= 1'b0;
    else if (tick_take) tick_r <= 1'b0;
    else if (tick) tick_r <= 1'b1;                    // the tick is latched until the core is clocked
  end
  assign clk_req = en_d | en_q;
  wire core_clk;
  `NEAT_FB_ICG(u_icg_core, clk, en_q, core_clk)

  // ------------------------------------------------ configuration: the input matrix and the read-out bytes
  // All of it sits behind one clock gate that runs only while configuration words arrive. Other addresses are ignored.
  //   Input matrix: one register of P*WB bits per channel behind one clock gate per row. The image carries a row in
  //   WPR = 3 words, which the testbench sends with ascending addresses: the first words of a row wait in a shift
  //   register, and the row is written when its last word is on the port. The shift register stands still in that
  //   cycle, so the row never takes a value that is changing. (Earlier every word had its own clock gate; the 288
  //   small clock trees and a one-hot read-out made this store the place where the global router did not finish.)
  //   Read-out bytes: one register and one clock gate per word.
  assign cfg_ready = 1'b1;
  wire wr_clk;
  `NEAT_FB_ICG(u_icg_wr, clk, cfg_valid, wr_clk)
  wire [NIN-1:0] row_we;                              // the word on the port is the last word of row r
  wire stg_clk;
  `NEAT_FB_ICG(u_icg_stg, wr_clk, ~(|row_we), stg_clk)
  reg  [32*(WPR-1)-1:0] stg;                          // the words before the one on the port, newest in the low bits
  always @(posedge stg_clk) stg <= {stg, cfg_data};   // keeps the low 32 * (WPR - 1) bits
  wire [32*WPR-1:0] row_d;                            // a row as the image holds it: word 0 in the low bits
  genvar gs;
  generate for (gs = 0; gs < WPR - 1; gs = gs + 1) begin : g_rd
    assign row_d[32*gs +: 32] = stg[32*(WPR-2-gs) +: 32];
  end endgenerate
  assign row_d[32*(WPR-1) +: 32] = cfg_data;
  wire [P*WB-1:0] row_q [0:127];                      // rows 96 to 127 do not exist and read as zero
  genvar ga;
  generate for (ga = 0; ga < 128; ga = ga + 1) begin : g_row
    if (ga < NIN) begin : g_r
      wire rclk;
      assign row_we[ga] = (cfg_addr == WPR * ga + WPR - 1);
      `NEAT_FB_ICG(u_icg_r, wr_clk, row_we[ga], rclk)
      reg [P*WB-1:0] rq;
      always @(posedge rclk) rq <= row_d[P*WB-1:0];
      assign row_q[ga] = rq;
    end else begin : g_z
      assign row_q[ga] = {(P*WB){1'b0}};
    end
  end endgenerate
  wire [32*NRO-1:0] cfg_ro;
  generate for (ga = 0; ga < NRO; ga = ga + 1) begin : g_cw
    wire wclk;
    `NEAT_FB_ICG(u_icg_w, wr_clk, (cfg_addr == NWI + ga), wclk)
    reg [31:0] wq;
    always @(posedge wclk) wq <= cfg_data;
    assign cfg_ro[32*ga +: 32] = wq;
  end endgenerate
  wire [H2*48-1:0] ro_w = cfg_ro[0 +: H2*48];         // neuron k: {w5y, w5x, w3y, w3x, w0y, w0x}

  // ------------------------------------------------ input projection: 20 sums, the session's 4-bit weights
  // The event's channel is registered and selects the stored row through a multiplexer, as in our second entry.
  // After reset, and for a channel above 95, the selected row is one of the empty ones.
  assign ev_ready = idle & en_q & ~tick_q;
  wire   ev_take  = ev_valid & ev_ready & ev_ok;      // an event is accepted at this edge
  reg  [6:0] ch_q;
  wire c_in_clk, a_in_clk;
  `NEAT_FB_ICG(u_icg_cin, core_clk, reset | ev_take, c_in_clk)
  always @(posedge c_in_clk) ch_q <= reset ? 7'd127 : ev_ch;
  wire [P*WB-1:0] w_in = row_q[ch_q];
  wire filt = (st == F_FILT);
  `NEAT_FB_ICG(u_icg_ain, core_clk, reset | rq_in | filt, a_in_clk)
  wire [AIB*P-1:0] x_iso;                             // operand isolation: the filter sees the sums only in F_FILT
  genvar gc;
  generate for (gc = 0; gc < P; gc = gc + 1) begin : g_in
    reg [AIB-1:0] a;
    always @(posedge a_in_clk)
      a <= (reset | filt) ? {AIB{1'b0}} : a + {{(AIB-WB){w_in[WB*gc+WB-1]}}, w_in[WB*gc +: WB]};
    assign x_iso[AIB*gc +: AIB] = a & {AIB{filt}};
  end endgenerate
  // ------------------------------------------------ filter bank: one pulse per bin
  wire f_clk;
  `NEAT_FB_ICG(u_icg_f, core_clk, reset | filt, f_clk)
  wire [FB*F-1:0] fq;                                 // features, index q * P + c
  generate for (gc = 0; gc < P; gc = gc + 1) begin : g_fch
    wire [4*FB-1:0] f4;
    neat_fb_ch #(.AIB(AIB), .SB(SB), .XS(XS), .FB(FB)) u_fch (.clk(f_clk), .reset(reset),
      .x(x_iso[AIB*gc +: AIB]), .f(f4));
    assign fq[FB*(0*P+gc) +: FB] = f4[0*FB +: FB];
    assign fq[FB*(1*P+gc) +: FB] = f4[1*FB +: FB];
    assign fq[FB*(2*P+gc) +: FB] = f4[2*FB +: FB];
    assign fq[FB*(3*P+gc) +: FB] = f4[3*FB +: FB];
  end endgenerate
  // the last sent features (what L1 holds): committed once per bin, in F_CM1.
  // Ours: a dead-band per feature block (DB0..DB3, in the order G0, G1, G3, LP). A feature of a block with dead-band
  // n > 1 is sent only when it differs from the last sent value by n or more, and only then is the sent value
  // replaced; with n = 1 every change is sent, as in smallwave's circuit. nz_f does not change between F_LD1, where the
  // pending mask takes it, and F_CM1, where ft takes the sent features: fq and ft are both constant in between.
  wire ft_clk;
  `NEAT_FB_ICG(u_icg_ft, core_clk, reset | (st == F_CM1), ft_clk)
  reg  [FB*F-1:0] ft;
  wire [FB*F-1:0] ft_d;
  always @(posedge ft_clk) ft <= reset ? {FB*F{1'b0}} : ft_d;
  wire [F-1:0] nz_f;
  genvar gj;
  generate for (gj = 0; gj < F; gj = gj + 1) begin : g_nzf
    localparam integer DBN = (gj < P) ? DB0 : (gj < 2 * P) ? DB1 : (gj < 3 * P) ? DB2 : DB3;
    if (DBN > 1) begin : g_db
      wire signed [FB:0] dj = $signed({fq[FB*gj+FB-1], fq[FB*gj +: FB]}) - $signed({ft[FB*gj+FB-1], ft[FB*gj +: FB]});
      assign nz_f[gj] = (dj >= DBN) | (dj <= -DBN);
      assign ft_d[FB*gj +: FB] = nz_f[gj] ? fq[FB*gj +: FB] : ft[FB*gj +: FB];
    end else begin : g_all
      assign nz_f[gj] = (fq[FB*gj +: FB] != ft[FB*gj +: FB]);
      assign ft_d[FB*gj +: FB] = fq[FB*gj +: FB];
    end
  end endgenerate

  // ------------------------------------------------ shared pending mask, lowest first (6 blocks of 16, gated)
  localparam integer NP = (H1 > F ? H1 : F);
  localparam integer NPB = (NP + 15) / 16;
  reg  [NP-1:0] pend;
  wire [NP-1:0] grant = pend & (~pend + 1'b1);
  wire          any   = |pend;
  wire run1 = (st == F_RUN1), run2 = (st == F_RUN2), run3 = (st == F_RUN3);
  wire take = (run1 | run2 | run3) & any;
  wire [H1-1:0] nz_h1;
  wire [H2-1:0] nz_h2;
  wire [NP-1:0] pend_ld = (st == F_LD1) ? {{(NP-F){1'b0}}, nz_f} : (st == F_CM1) ? {{(NP-H1){1'b0}}, nz_h1} :
                                                                     {{(NP-H2){1'b0}}, nz_h2};
  wire ld = (st == F_LD1) | (st == F_CM1) | (st == F_CM2);
  genvar gp;
  generate for (gp = 0; gp < NPB; gp = gp + 1) begin : g_pend
    localparam integer LO = 16 * gp, W = (NP - LO < 16) ? NP - LO : 16;
    wire p_clk;
    `NEAT_FB_ICG(u_icg_p, core_clk, reset | ld | (take & (|grant[LO +: W])), p_clk)
    always @(posedge p_clk) pend[LO +: W] <= reset ? {W{1'b0}} : ld ? pend_ld[LO +: W] : (pend[LO +: W] & ~grant[LO +: W]);
  end endgenerate

  // ------------------------------------------------ L1: row = changed feature j, delta = f[j] - ft[j]
  wire [F-1:0] g1 = grant[F-1:0] & {F{run1}};         // isolated grant
  reg  [FB-1:0] sf, st_;
  integer i;
  always @* begin
    sf = {FB{1'b0}}; st_ = {FB{1'b0}};
    for (i = 0; i < F; i = i + 1) begin
      sf  = sf  | (fq[FB*i +: FB] & {FB{g1[i]}});
      st_ = st_ | (ft[FB*i +: FB] & {FB{g1[i]}});
    end
  end
  wire signed [FB:0] dd1 = $signed({sf[FB-1], sf}) - $signed({st_[FB-1], st_});
  // L2: row = changed h1 neuron k, delta = h1[k] - h1o[k] (h1 in 0..127)
  wire [H1-1:0] g2 = grant[H1-1:0] & {H1{run2}};
  wire [HB*H1-1:0] h1, h1o_w;
  reg  [HB-1:0] sh, sho;
  always @* begin
    sh = {HB{1'b0}}; sho = {HB{1'b0}};
    for (i = 0; i < H1; i = i + 1) begin
      sh  = sh  | (h1[HB*i +: HB]    & {HB{g2[i]}});
      sho = sho | (h1o_w[HB*i +: HB] & {HB{g2[i]}});
    end
  end
  wire signed [HB:0] dd2 = $signed({1'b0, sh}) - $signed({1'b0, sho});
  // registered one-hot row codes and the broadcast change (sign, magnitude), one register set per layer
  reg  [NA1-1:0] ra1; reg [15:0] rb1; reg ds1; reg [FB-1:0] dm1;
  reg  [NA2-1:0] ra2; reg [15:0] rb2; reg ds2; reg [FB-1:0] dm2;
  reg  [NA1-1:0] ra1_d; reg [15:0] rb1_d; reg [NA2-1:0] ra2_d; reg [15:0] rb2_d;
  always @* begin
    ra1_d = 0; rb1_d = 0; ra2_d = 0; rb2_d = 0;
    for (i = 0; i < F; i = i + 1)  if (g1[i]) begin ra1_d[i / 16] = 1'b1; rb1_d[i % 16] = 1'b1; end
    for (i = 0; i < H1; i = i + 1) if (g2[i]) begin ra2_d[i / 16] = 1'b1; rb2_d[i % 16] = 1'b1; end
  end
  wire r1_clk, r2_clk;
  `NEAT_FB_ICG(u_icg_r1, core_clk, reset | (run1 & any), r1_clk)
  `NEAT_FB_ICG(u_icg_r2, core_clk, reset | (run2 & any), r2_clk)
  always @(posedge r1_clk) begin
    ra1 <= reset ? 0 : ra1_d; rb1 <= reset ? 0 : rb1_d;
    ds1 <= reset ? 1'b0 : dd1[FB]; dm1 <= reset ? 0 : (dd1[FB] ? -dd1[FB-1:0] : dd1[FB-1:0]);
  end
  always @(posedge r2_clk) begin
    ra2 <= reset ? 0 : ra2_d; rb2 <= reset ? 0 : rb2_d;
    ds2 <= reset ? 1'b0 : dd2[HB]; dm2 <= reset ? 0 : {{(FB-HB){1'b0}}, (dd2[HB] ? -dd2[HB-1:0] : dd2[HB-1:0])};
  end
  wire [3*H1-1:0] code1;
  wire [3*H2-1:0] code2;
  neat_fb_rom_l1 u_r1 (.ra(ra1), .rb(rb1), .w(code1));
  neat_fb_rom_l2 u_r2 (.ra(ra2), .rb(rb2), .w(code2));
  wire m1_clk, m2_clk;
  `NEAT_FB_ICG(u_icg_m1, core_clk, reset | rq1, m1_clk)
  `NEAT_FB_ICG(u_icg_m2, core_clk, reset | rq2, m2_clk)
  // ReLU with operand isolation: the logic sees the sums only while the next layer reads them
  wire iso1 = (st == F_CM1) | run2 | (st == F_CM2);
  wire iso2 = (st == F_CM2) | run3 | f_out;
  function automatic [HB-1:0] relu;
    input signed [AW1-1:0] a;
    reg [AW1-1:0] t;
    begin
      t = a + (1 << (HS - 1));
      if (a[AW1-1]) relu = 0;
      else if (|(t[AW1-1:0] >> (HS + HB))) relu = {HB{1'b1}};
      else relu = t[HS +: HB];
    end
  endfunction
  wire h1_clk, h2_clk;
  `NEAT_FB_ICG(u_icg_h1, core_clk, reset | (st == F_CM2), h1_clk)
  `NEAT_FB_ICG(u_icg_h2, core_clk, reset | f_out, h2_clk)
  genvar gk;
  generate for (gk = 0; gk < H1; gk = gk + 1) begin : g_l1
    wire signed [AW1-1:0] a;
    neat_fb_nrn #(.AW(AW1), .DB(FB)) u_n (.clk(m1_clk), .reset(reset), .code(code1[3*gk +: 3]), .d_sign(ds1),
      .d_mag(dm1), .acc(a));
    assign h1[HB*gk +: HB] = relu(a & {AW1{iso1}});
    reg [HB-1:0] ho;
    always @(posedge h1_clk) ho <= reset ? {HB{1'b0}} : h1[HB*gk +: HB];
    assign h1o_w[HB*gk +: HB] = ho;
    assign nz_h1[gk] = (h1[HB*gk +: HB] != ho);
  end endgenerate
  wire [HB*H2-1:0] h2, h2o_w;
  generate for (gk = 0; gk < H2; gk = gk + 1) begin : g_l2
    wire signed [AW2-1:0] a;
    neat_fb_nrn #(.AW(AW2), .DB(FB)) u_n (.clk(m2_clk), .reset(reset), .code(code2[3*gk +: 3]), .d_sign(ds2),
      .d_mag(dm2), .acc(a));
    assign h2[HB*gk +: HB] = relu(a & {AW2{iso2}});
    reg [HB-1:0] ho;
    always @(posedge h2_clk) ho <= reset ? {HB{1'b0}} : h2[HB*gk +: HB];
    assign h2o_w[HB*gk +: HB] = ho;
    assign nz_h2[gk] = (h2[HB*gk +: HB] != ho);
  end endgenerate

  // ------------------------------------------------ read-out: 3 taps x 2 axes, products of the changed h2
  wire [H2-1:0] g3 = grant[H2-1:0] & {H2{run3}};
  reg  [HB-1:0] s3h, s3o;
  reg  [47:0]   s3w;
  always @* begin
    s3h = 0; s3o = 0; s3w = 0;
    for (i = 0; i < H2; i = i + 1) begin
      s3h = s3h | (h2[HB*i +: HB]    & {HB{g3[i]}});
      s3o = s3o | (h2o_w[HB*i +: HB] & {HB{g3[i]}});
      s3w = s3w | (ro_w[48*i +: 48]  & {48{g3[i]}});
    end
  end
  wire p_clk3, u_clk, o_clk;
  `NEAT_FB_ICG(u_icg_p3, core_clk, reset | (run3 & any), p_clk3)
  reg signed [HB:0] pd;                               // the change of the selected h2
  reg [47:0] pw;                                      // its six read-out weights
  always @(posedge p_clk3) begin
    pd <= reset ? 0 : $signed({1'b0, s3h}) - $signed({1'b0, s3o});
    pw <= reset ? 0 : s3w;
  end
  `NEAT_FB_ICG(u_icg_u, core_clk, reset | rq3, u_clk)
  wire signed [UB-1:0] u [0:5];                       // u0x u0y u3x u3y u5x u5y
  genvar gt;
  generate for (gt = 0; gt < 6; gt = gt + 1) begin : g_u
    wire signed [HB+8:0] pr = pd * $signed(pw[8*gt +: 8]);
    reg  signed [UB-1:0] ur;
    always @(posedge u_clk) ur <= reset ? {UB{1'b0}} : ur + {{(UB-HB-9){pr[HB+8]}}, pr};
    assign u[gt] = ur;
  end endgenerate
  // output taps, once per bin in the output cycle, as the joint read-out of the pipeline (floor-leak integrators in
  // gain form, like the spiking read-out): Z3 += u3 - (Z3 >>> 3), Z5 += u5 - (Z5 >>> 5); y = (u0 >>> S0) + (Z3 >>> S3)
  // + (Z5 >>> S5), the shifts S0, S3, S5 fitted by the pipeline (shared by the sessions)
  `NEAT_FB_ICG(u_icg_o, core_clk, reset | f_out, o_clk)
  reg signed [UB+RK5-1:0] z3x, z3y, z5x, z5y;
  always @(posedge o_clk) begin
    if (reset) begin z3x <= 0; z3y <= 0; z5x <= 0; z5y <= 0; end
    else begin
      z3x <= z3x - (z3x >>> RK3) + u[2]; z3y <= z3y - (z3y >>> RK3) + u[3];
      z5x <= z5x - (z5x >>> RK5) + u[4]; z5y <= z5y - (z5y >>> RK5) + u[5];
    end
  end
  wire signed [YB-1:0] yx = (u[0] >>> S0) + (z3x >>> S3) + (z5x >>> S5);
  wire signed [YB-1:0] yy = (u[1] >>> S0) + (z3y >>> S3) + (z5y >>> S5);

  // ------------------------------------------------ control (core_clk)
  always @(posedge core_clk) begin
    if (reset) begin
      st <= F_IDLE; f_out <= 1'b0; done_q <= 1'b0; rq_in <= 1'b0; rq1 <= 1'b0; rq2 <= 1'b0; rq3 <= 1'b0;
    end else begin
      rq_in <= ev_take;
      rq1 <= run1 & any; rq2 <= run2 & any; rq3 <= run3 & any;
      f_out <= 1'b0; done_q <= f_out;
      case (st)
        F_IDLE: if (start) st <= F_FILT;              // the last event's row is added at this edge too
        F_FILT: st <= F_LD1;
        F_LD1:  st <= F_RUN1;
        F_RUN1: if (!any) st <= F_CM1;                // the last row is added at this edge
        F_CM1:  st <= F_RUN2;                         // ft = f; pend = changed h1
        F_RUN2: if (!any) st <= F_CM2;
        F_CM2:  st <= F_RUN3;                         // h1o = h1; pend = changed h2
        F_RUN3: if (!any) begin st <= F_IDLE; f_out <= 1'b1; end   // the last product is added at this edge
        default: st <= F_IDLE;
      endcase
    end
  end
  assign out_valid = done_q;

  // ------------------------------------------------ output: optional high-pass, as in rtl/neat_snn.v
  // out = y - mean(y), the mean a leaky running average with time constant 2^HP bins. lp holds the mean scaled by
  // 2^HP and is updated once per bin, at the end of the out_valid cycle. The output is registered at the same edge
  // and holds until the next bin: rtl/neat_decoder.v reads it when both parts are done.
  wire o2_clk;
  `NEAT_FB_ICG(u_icg_o2, core_clk, reset | done_q, o2_clk)
  reg  signed [YB:0] ox, oy;
  generate if (HP > 0) begin : g_hp
    reg  signed [YB+HP-1:0] lpx, lpy;
    wire signed [YB+HP-1:0] mx = lpx >>> HP;
    wire signed [YB+HP-1:0] my = lpy >>> HP;
    wire signed [YB:0] hx = {yx[YB-1], yx} - mx[YB:0];
    wire signed [YB:0] hy = {yy[YB-1], yy} - my[YB:0];
    always @(posedge o2_clk) begin
      if (reset) begin lpx <= {(YB+HP){1'b0}}; lpy <= {(YB+HP){1'b0}}; ox <= {(YB+1){1'b0}}; oy <= {(YB+1){1'b0}}; end
      else begin
        lpx <= lpx + {{(HP-1){hx[YB]}}, hx};
        lpy <= lpy + {{(HP-1){hy[YB]}}, hy};
        ox <= hx; oy <= hy;
      end
    end
  end else begin : g_nohp
    always @(posedge o2_clk) begin
      if (reset) begin ox <= {(YB+1){1'b0}}; oy <= {(YB+1){1'b0}}; end
      else begin ox <= {yx[YB-1], yx}; oy <= {yy[YB-1], yy}; end
    end
  end endgenerate
  assign out_x = {{(31-YB){ox[YB]}}, ox};
  assign out_y = {{(31-YB){oy[YB]}}, oy};
endmodule
