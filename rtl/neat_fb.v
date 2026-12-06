`timescale 1ns/1ps
`include "neat_config.vh"       // generated: NEAT_FB_H1, NEAT_FB_H2, NEAT_FB_S0, NEAT_FB_S3, NEAT_FB_S5, NEAT_FB_KHP
// neat_fb: the filter-bank part of the hybrid decoder. A filter bank before a small network with power-of-two
// weights (96 -> 20 sums -> 80 filter features -> 96 -> 48, ReLU), with its own read-out and high-pass.
//
// Where it comes from. The circuit is rtl/hyb_fb.v of smallwave's entry SNN-FB (Apache-2.0): the filter channel
// (neat_fb_ch), the neuron (neat_fb_nrn), the change-only updates of the two layers through one pending mask, the
// registered one-hot row codes, the sign-magnitude broadcast and the read-out products are theirs, unchanged but for
// the names. smallwave credit J.d'Arc's GamAM-MLP (Apache-2.0) for the filter bank before a power-of-two network and
// for the change-only updates. Ours:
//   * the input matrix is loaded per session (4 bits per weight, 80 bits per input channel, in flip-flops behind one
//     clock gate per configuration word) and read through the one-hot row lines; theirs is fixed logic, the same for
//     the three sessions. The network that runs here is the one of pipeline/fb_train.py, which has one input
//     matrix per session;
//   * the module is a decoder part of its own, with the interface of rtl/neat_snn.v: it takes the configuration
//     words of its address range, accepts an event only when the other part accepts it too (ev_ok), keeps its own
//     core clock gate and clock request, and ends a bin with one out_valid cycle;
//   * its read-out has its own high-pass, so that rtl/neat_decoder.v can add the outputs of the two parts.
// The integer model is pipeline/fbs_int.py.
//
// Per bin (all integer):
//   events:  acc[c] += Win[ch][c]                     (in the cycle after the event is taken)
//   tick:    one cycle: every stage i of every channel: z += in - (z >>> K); S = z >>> K
//            (stage 0 and the slow stage 4 take x = acc << XS; stage i takes the new S of stage i-1); acc = 0
//            features f = sat8(round(S >> m)) of stages 0, 1, 3 and 4  -> 4 P features, index q * P + c
//   L1:      for every feature whose value changed (f != ft): a1[k] += W1[j][k] * (f[j] - ft[j]); then ft = f
//   L2:      h1 = clamp((a1 + 8) >> 4, 0, 127); for every h1 that changed: a2 += W2 * dh1; then h1o = h1
//   out:     h2 likewise; for every changed h2: u[t][axis] += w_ro[t][k][axis] * dh2  (t = taps 0, 3, 5)
//            Z3 += u3 - (Z3>>>3), Z5 += u5 - (Z5>>>5);  y = (u0>>>S0) + (Z3>>>S3) + (Z5>>>S5)
//            out = y - (lp >>> HP);  lp += out          (in the out_valid cycle)
// Cycles per bin: 6 and one for every changed feature, changed h1 and changed h2 (about 45 on the test data).
//
// Configuration (cfg_ready is always 1): word 3 r + w (r = 0..95, w = 0..2) holds the weights 8 w .. 8 w + 7 of
// input channel r, 4 bits each, the first in the lowest bits (word 2 holds four weights); then 72 words with the
// read-out bytes: byte 6 k + t of neuron k, t = w0x, w0y, w3x, w3y, w5x, w5y, the first byte in the lowest bits.
`ifdef NEAT_SYNTH
  `define NEAT_FB_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_FB_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
// one persistent PoT neuron: acc += (+-)(mag << {0,1,2}) or nothing
(* keep_hierarchy *)
module neat_fb_nrn #(parameter integer AW = 16, parameter integer DB = 8) (
  input  wire                 clk,      // gated: pulses only in add cycles of this layer
  input  wire                 reset,
  input  wire [2:0]           code,     // {sign, mag}: mag 0 -> 0, 1 -> x1, 2 -> x2, 3 -> x4
  input  wire                 d_sign,
  input  wire [DB-1:0]        d_mag,
  output reg  signed [AW-1:0] acc
);
  wire s1 = ~code[1] &  code[0], s2 = code[1] & ~code[0], s4 = code[1] & code[0];
  wire neg = (code[1] | code[0]) & (code[2] ^ d_sign);
  wire [DB+1:0] m = ({DB+2{s1}} & {2'b00, d_mag}) | ({DB+2{s2}} & {1'b0, d_mag, 1'b0}) | ({DB+2{s4}} & {d_mag, 2'b00});
  wire [AW-1:0] t = {{(AW-DB-2){1'b0}}, m} ^ {AW{neg}};
  always @(posedge clk) acc <= reset ? {AW{1'b0}} : acc + t + {{(AW-1){1'b0}}, neg};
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
  input  wire signed [AIB-1:0] x,       // the bin's projected input (isolated: 0 outside the filter cycle)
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
  parameter integer HP = `NEAT_FB_KHP                 // output high-pass shift (0: none)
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
  // Each word has its own clock gate, opened when a valid word carries its address; all of them sit behind one gate
  // that runs only while configuration words arrive. Other addresses are ignored.
  assign cfg_ready = 1'b1;
  wire wr_clk;
  `NEAT_FB_ICG(u_icg_wr, clk, cfg_valid, wr_clk)
  wire [32*NCW-1:0] cfg;
  genvar ga;
  generate for (ga = 0; ga < NCW; ga = ga + 1) begin : g_cw
    wire wclk;
    `NEAT_FB_ICG(u_icg_w, wr_clk, (cfg_addr == ga), wclk)
    reg [31:0] wq;
    always @(posedge wclk) wq <= cfg_data;
    assign cfg[32*ga +: 32] = wq;
  end endgenerate
  wire [H2*48-1:0] ro_w = cfg[32*NWI +: H2*48];       // neuron k: {w5y, w5x, w3y, w3x, w0y, w0x}

  // ------------------------------------------------ input projection: 20 sums, the session's 4-bit weights
  // The event's channel is registered as two one-hot codes (ra = ch / 16, rb = ch % 16). Row line r = ra & rb selects
  // the stored row r; only the lines and the weight bits of the selected rows switch.
  assign ev_ready = idle & en_q & ~tick_q;
  wire   ev_take  = ev_valid & ev_ready & ev_ok;      // an event is accepted at this edge
  reg  [NAI-1:0] ra_in;
  reg  [15:0]    rb_in;
  wire c_in_clk, a_in_clk;
  `NEAT_FB_ICG(u_icg_cin, core_clk, reset | ev_take, c_in_clk)
  always @(posedge c_in_clk) begin
    ra_in <= reset ? {NAI{1'b0}} : ({{(NAI-1){1'b0}}, 1'b1} << ev_ch[6:4]);
    rb_in <= reset ? 16'd0 : (16'd1 << ev_ch[3:0]);
  end
  wire [P*WB-1:0] w_in;
  genvar gr, gb;
  generate for (gb = 0; gb < P * WB; gb = gb + 1) begin : g_wb
    wire [NIN-1:0] t;
    for (gr = 0; gr < NIN; gr = gr + 1) begin : g_r
      assign t[gr] = ra_in[gr / 16] & rb_in[gr % 16] & cfg[32*WPR*gr + gb];
    end
    assign w_in[gb] = |t;
  end endgenerate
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
  // the last sent features (what L1 holds): committed once per bin, in F_CM1
  wire ft_clk;
  `NEAT_FB_ICG(u_icg_ft, core_clk, reset | (st == F_CM1), ft_clk)
  reg  [FB*F-1:0] ft;
  always @(posedge ft_clk) ft <= reset ? {FB*F{1'b0}} : fq;
  wire [F-1:0] nz_f;
  genvar gj;
  generate for (gj = 0; gj < F; gj = gj + 1) begin : g_nzf
    assign nz_f[gj] = (fq[FB*gj +: FB] != ft[FB*gj +: FB]);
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
