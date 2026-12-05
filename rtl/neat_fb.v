`timescale 1ns/1ps
`include "neat_config.vh"
// The filter-bank part of the hybrid decoder (rtl/neat_decoder.v instantiates it beside the spiking part,
// rtl/neat_snn.v).
//
// This file is rtl/neat_decoder.v of J.d'Arc's entry "GamAM-MLP (Delta-Event PoT3)" to the NEAT Open Hardware
// Challenge (submissions/jdarc_1 of the challenge repository), licensed under the Apache License 2.0. Changed here:
//   * the module is named neat_fb (it was the top level, neat_decoder);
//   * the macros of the generated configuration are named NEAT_FB_... (they were NEAT_...);
//   * the generated weights (neat_weights.vh) are included by rtl/neat_decoder.v, not here;
//   * the input ev_ok: an event is taken only in a cycle in which the other part takes it too;
//   * the ports snap_ev and df0..df3 of neat_fch are declared without "signed". The module keeps its hierarchy, and
//     the timing tool of our build of the flow does not read "signed" on a port of the synthesised netlist. The bits
//     are the same: snap_ev is only used inside a concatenation, df0..df3 are only assigned, and the nets connected
//     outside have the ports' widths.
//   * low-power version (branch low-power), three more changes:
//       - the input projection is stored with 4 bits per weight (it was 6): 24 banks of 320 flip-flops, 7 680 in
//         all (11 520 before). The image keeps its 6-bit fields; only the low 4 bits of a field are stored and they
//         are sign-extended in the adders. pipeline/fb_train.py trains the weights for -7..7;
//       - each neuron's accumulator (neat_pot3_nrn) has its own clock gate behind the layer's clock, open only in a
//         cycle that adds a nonzero weight. Before, a zero weight held the value but the flip-flops were clocked;
//       - half of the hidden weights are zero (training, pipeline/fb_train.py), so half of those cycles are skipped.
//   * hold time: the four registers on the ungated clock (en, tick, wr_en, wr_en2) are followed by six delay cells
//     each, and the enable of every neuron's clock gate by one (rtl/neat_hold.v). In our layout of the hybrid the
//     flow's own repair left paths from these registers short at the fast corner.
// Nothing else is changed. The original description follows.
//
// NEAT Open Hardware Challenge: Lossless Temporal Delta-Event PoT3 GamAM-MLP Decoder.
//
// Microarchitecture:
//   0. Clocking: 4 FFs (en_q, tick_q, wr_en_q, wr_en_q2) on root clk; all 46 ICGs sit at level-1 on clk.
//   1. Configuration Storage: 32 edge-triggered FF banks fed by a 512b staging register on wr_clk (zero SRAM22).
//   2. Event Frontend (ev_clk): holds last event channel on win_mem mux, accumulating 20 signed 18-bit projections.
//   3. 5-Cycle Per-Stage-Clocked Filterbank (20x neat_fch on fclk_s[0..4]): 5 cycles/bin total (1 clock pulse/bin
//      per stage), emitting 80 signed 9-bit temporal feature deltas df = feat[t] - feat[t-1] and df_nz.
//   4. Lossless Delta-Event PoT3 Trunk (96 L1 + 48 L2 persistent neurons on mac_clk_l1/l2, hreg1_clk/hreg2_clk):
//      accumulators persist across bins and receive only nonzero temporal deltas in sign-magnitude form
//      (d_sign, d_mag[7:0]). Local 3-bit PoT3 ROM outputs are registered (code_r) before one-hot shift-add logic.
//   5. Delta Readout, Folded Skip & Output Filter (ro_clk, out_clk): persistent d0/d3/d5/b updated via 6 shared
//      registered-input 9x8 multipliers (skip branch folded into ST_L1_RUN); 1-cycle ST_OUT updates L3, L5, L_HP.

`ifndef NEAT_ICG
`ifdef NEAT_SYNTH
  `define NEAT_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
`endif

// ------------------------------------------------------------------ Atomic Persistent Delta PoT3 Neuron Datapath
// Instantiated inside each (* keep_hierarchy *) neat_l1_nrn_k / neat_l2_nrn_k in neat_weights.vh.
module neat_pot3_nrn (
  input  wire               mac_clk,
  input  wire               reset,
  input  wire               rom_en,
  input  wire               mac_en,
  input  wire [2:0]         rom_code,
  input  wire               d_sign,
  input  wire [7:0]         d_mag,
  output reg  signed [15:0] acc
);
  // Stage A: register 3-bit sign-magnitude PoT3 code behind local ROM
  // code_r[2] = sign (0:+, 1:-), code_r[1:0] = mag (00:0, 01:x1, 10:x2, 11:x4)
  reg [2:0] code_r;
  always @(posedge mac_clk) begin
    if (reset)       code_r <= 3'd0;
    else if (rom_en) code_r <= rom_code;
    else             code_r <= 3'd0;
  end

  // Stage B: one-hot magnitude shift and sign-gated two's-complement accumulation
  (* keep *) wire s1 = ~code_r[1] &  code_r[0];
  (* keep *) wire s2 =  code_r[1] & ~code_r[0];
  (* keep *) wire s4 =  code_r[1] &  code_r[0];
  wire            nz_w     = code_r[1] | code_r[0];
  wire            eff_sign = nz_w & (code_r[2] ^ d_sign);

  wire [9:0] mag10;
  assign mag10[0] = (s1 & d_mag[0]);
  assign mag10[1] = (s1 & d_mag[1]) | (s2 & d_mag[0]);
  assign mag10[2] = (s1 & d_mag[2]) | (s2 & d_mag[1]) | (s4 & d_mag[0]);
  assign mag10[3] = (s1 & d_mag[3]) | (s2 & d_mag[2]) | (s4 & d_mag[1]);
  assign mag10[4] = (s1 & d_mag[4]) | (s2 & d_mag[3]) | (s4 & d_mag[2]);
  assign mag10[5] = (s1 & d_mag[5]) | (s2 & d_mag[4]) | (s4 & d_mag[3]);
  assign mag10[6] = (s1 & d_mag[6]) | (s2 & d_mag[5]) | (s4 & d_mag[4]);
  assign mag10[7] = (s1 & d_mag[7]) | (s2 & d_mag[6]) | (s4 & d_mag[5]);
  assign mag10[8] =                   (s2 & d_mag[7]) | (s4 & d_mag[6]);
  assign mag10[9] =                                     (s4 & d_mag[7]);

  wire [10:0] term11 = {1'b0, mag10} ^ {11{eff_sign}};
  wire        acc_ce = mac_en & nz_w;

  // The accumulator has its own clock gate: it is clocked only in a cycle that adds a nonzero weight (and in reset).
  // code_r and mac_en change after a clock edge and are stable while mac_clk is low, when the gate samples them.
  wire        acc_clk, acc_en;
  neat_hold #(.N(1)) u_h_ce (.a(reset | acc_ce), .y(acc_en));    // one delay cell: hold of the gate's enable
  `NEAT_ICG(u_icg_acc, mac_clk, acc_en, acc_clk)
  always @(posedge acc_clk) begin
    if (reset) acc <= 16'sd0;
    else       acc <= acc + $signed({{5{term11[10]}}, term11}) + $signed({15'd0, eff_sign});
  end
endmodule

// Per-channel 5-stage local filterbank and temporal delta unit.
// Each stage clocks once per bin on its dedicated level-1 ICG fclk[s].
(* keep_hierarchy *)
module neat_fch #(
  parameter integer K0 = 3,
  parameter integer K1 = 4,
  parameter integer K2 = 5,
  parameter integer K3 = 6,
  parameter integer K4 = 8,
  parameter integer Q0 = 8,
  parameter integer Q1 = 7,
  parameter integer Q2 = 7,
  parameter integer Q3 = 6
) (
  input  wire [4:0]        fclk,
  input  wire              reset,
  input  wire [17:0]       snap_ev,
  output reg  [8:0]        df0,
  output reg  [8:0]        df1,
  output reg  [8:0]        df2,
  output reg  [8:0]        df3,
  output reg               dnz0,
  output reg               dnz1,
  output reg               dnz2,
  output reg               dnz3
);
  localparam signed [7:0]  Z8  = 8'sd0;
  localparam signed [8:0]  Z9  = 9'sd0;
  localparam signed [19:0] Z20 = 20'sd0;

  function automatic signed [19:0] sat20_26;
    input signed [25:0] x;
    begin
      if (x > 26'sd524287)       sat20_26 = 20'sd524287;
      else if (x < -26'sd524288) sat20_26 = -20'sd524288;
      else                       sat20_26 = x[19:0];
    end
  endfunction

  function automatic signed [19:0] sat20_22;
    input signed [21:0] x;
    begin
      if (x > 22'sd524287)       sat20_22 = 20'sd524287;
      else if (x < -22'sd524288) sat20_22 = -20'sd524288;
      else                       sat20_22 = x[19:0];
    end
  endfunction

  function automatic signed [21:0] sext20_22;
    input signed [19:0] x;
    begin sext20_22 = {{2{x[19]}}, x}; end
  endfunction

  function automatic signed [7:0] sat8_ra_q8;
    input signed [19:0] x;
    reg signed [20:0] s;
    reg signed [12:0] q;
    begin
      s = $signed({x[19], x}) + (x[19] ? 21'sd127 : 21'sd128);
      q = s[20:8];
      if (q > 13'sd127)       sat8_ra_q8 = 8'sd127;
      else if (q < -13'sd128) sat8_ra_q8 = -8'sd128;
      else                    sat8_ra_q8 = q[7:0];
    end
  endfunction

  function automatic signed [7:0] sat8_ra_q7;
    input signed [19:0] x;
    reg signed [20:0] s;
    reg signed [13:0] q;
    begin
      s = $signed({x[19], x}) + (x[19] ? 21'sd63 : 21'sd64);
      q = s[20:7];
      if (q > 14'sd127)       sat8_ra_q7 = 8'sd127;
      else if (q < -14'sd128) sat8_ra_q7 = -8'sd128;
      else                    sat8_ra_q7 = q[7:0];
    end
  endfunction

  function automatic signed [7:0] sat8_ra_q6;
    input signed [19:0] x;
    reg signed [20:0] s;
    reg signed [14:0] q;
    begin
      s = $signed({x[19], x}) + (x[19] ? 21'sd31 : 21'sd32);
      q = s[20:6];
      if (q > 15'sd127)       sat8_ra_q6 = 8'sd127;
      else if (q < -15'sd128) sat8_ra_q6 = -8'sd128;
      else                    sat8_ra_q6 = q[7:0];
    end
  endfunction

  wire signed [19:0] x20 = sat20_26($signed({snap_ev, 8'd0}));

  reg signed [19:0] s0, s1, s2, s3, s4;
  reg [K0-1:0] r0;
  reg [K1-1:0] r1;
  reg [K2-1:0] r2;
  reg [K3-1:0] r3;
  reg [K4-1:0] r4;
  reg signed [7:0] ft0, ft1, ft2, ft3;

  // Stage 0 (K0=3, Q0=8)
  wire signed [21:0] d0   = sext20_22(x20) - sext20_22(s0) + $signed({{(22-K0){1'b0}}, r0});
  wire signed [19:0] sn0  = sat20_22(sext20_22(s0) + (d0 >>> K0));
  wire signed [7:0]  fq0  = sat8_ra_q8(sn0);
  always @(posedge fclk[0]) begin
    if (reset) begin
      s0 <= Z20; r0 <= {K0{1'b0}}; ft0 <= Z8; df0 <= Z9; dnz0 <= 1'b0;
    end else begin
      s0   <= sn0;
      r0   <= d0[K0-1:0];
      ft0  <= fq0;
      df0  <= $signed({fq0[7], fq0}) - $signed({ft0[7], ft0});
      dnz0 <= (fq0 != ft0);
    end
  end

  // Stage 1 (K1=4, Q1=7; reads registered s0)
  wire signed [21:0] d1   = sext20_22(s0) - sext20_22(s1) + $signed({{(22-K1){1'b0}}, r1});
  wire signed [19:0] sn1  = sat20_22(sext20_22(s1) + (d1 >>> K1));
  wire signed [7:0]  fq1  = sat8_ra_q7(sn1);
  always @(posedge fclk[1]) begin
    if (reset) begin
      s1 <= Z20; r1 <= {K1{1'b0}}; ft1 <= Z8; df1 <= Z9; dnz1 <= 1'b0;
    end else begin
      s1   <= sn1;
      r1   <= d1[K1-1:0];
      ft1  <= fq1;
      df1  <= $signed({fq1[7], fq1}) - $signed({ft1[7], ft1});
      dnz1 <= (fq1 != ft1);
    end
  end

  // Stage 2 (K2=5, unquantized intermediate pole)
  wire signed [21:0] d2   = sext20_22(s1) - sext20_22(s2) + $signed({{(22-K2){1'b0}}, r2});
  wire signed [19:0] sn2  = sat20_22(sext20_22(s2) + (d2 >>> K2));
  always @(posedge fclk[2]) begin
    if (reset) begin
      s2 <= Z20; r2 <= {K2{1'b0}};
    end else begin
      s2 <= sn2;
      r2 <= d2[K2-1:0];
    end
  end

  // Stage 3 (K3=6, Q2=7)
  wire signed [21:0] d3   = sext20_22(s2) - sext20_22(s3) + $signed({{(22-K3){1'b0}}, r3});
  wire signed [19:0] sn3  = sat20_22(sext20_22(s3) + (d3 >>> K3));
  wire signed [7:0]  fq2  = sat8_ra_q7(sn3);
  always @(posedge fclk[3]) begin
    if (reset) begin
      s3 <= Z20; r3 <= {K3{1'b0}}; ft2 <= Z8; df2 <= Z9; dnz2 <= 1'b0;
    end else begin
      s3   <= sn3;
      r3   <= d3[K3-1:0];
      ft2  <= fq2;
      df2  <= $signed({fq2[7], fq2}) - $signed({ft2[7], ft2});
      dnz2 <= (fq2 != ft2);
    end
  end

  // Stage 4 (K4=8, Q3=6)
  wire signed [21:0] d4   = sext20_22(x20) - sext20_22(s4) + $signed({{(22-K4){1'b0}}, r4});
  wire signed [19:0] sn4  = sat20_22(sext20_22(s4) + (d4 >>> K4));
  wire signed [7:0]  fq3  = sat8_ra_q6(sn4);
  always @(posedge fclk[4]) begin
    if (reset) begin
      s4 <= Z20; r4 <= {K4{1'b0}}; ft3 <= Z8; df3 <= Z9; dnz3 <= 1'b0;
    end else begin
      s4   <= sn4;
      r4   <= d4[K4-1:0];
      ft3  <= fq3;
      df3  <= $signed({fq3[7], fq3}) - $signed({ft3[7], ft3});
      dnz3 <= (fq3 != ft3);
    end
  end
endmodule

// (the generated modules neat_trunk_l1 and neat_trunk_l2 are in neat_weights.vh, included by rtl/neat_decoder.v)

// ------------------------------------------------------------------ Top-Level Decoder
module neat_fb (
  input  wire        clk,
  input  wire        reset,
  input  wire        cfg_valid,
  output wire        cfg_ready,
  input  wire [15:0] cfg_addr,
  input  wire [31:0] cfg_data,
  input  wire        ev_valid,
  input  wire        ev_ok,
  output wire        ev_ready,
  input  wire [6:0]  ev_ch,
  input  wire        tick,
  output reg         out_valid,
  output wire [31:0] out_x,
  output wire [31:0] out_y,
  output wire        clk_req
);
  localparam integer P   = 20;
  localparam integer D   = 80;
  localparam integer H1  = `NEAT_FB_H1;   // 96
  localparam integer H2  = `NEAT_FB_H2;   // 48
  localparam integer K0  = `NEAT_FB_K0;   // 3
  localparam integer K1  = `NEAT_FB_K1;   // 4
  localparam integer K2  = `NEAT_FB_K2;   // 5
  localparam integer K3  = `NEAT_FB_K3;   // 6
  localparam integer K4  = `NEAT_FB_K4;   // 8
  localparam integer Q0  = `NEAT_FB_Q0;   // 8
  localparam integer Q1  = `NEAT_FB_Q1;   // 7
  localparam integer Q2  = `NEAT_FB_Q2;   // 7
  localparam integer Q3  = `NEAT_FB_Q3;   // 6
  localparam integer RK3 = `NEAT_FB_RK3;  // 3
  localparam integer RK5 = `NEAT_FB_RK5;  // 5
  localparam integer KHP = `NEAT_FB_KHP;  // 11

  localparam integer H2W      = H2 / 4;      // 12
  localparam integer RO_WORDS = 6 * H2W;     // 72 (0x0180..0x01C7)
  localparam signed [7:0]  Z8  = 8'sd0;
  localparam signed [8:0]  Z9  = 9'sd0;
  localparam signed [15:0] Z16 = 16'sd0;
  localparam signed [23:0] Z24 = 24'sd0;

  // FSM states
  localparam [3:0]
    ST_IDLE    = 4'd0,
    ST_FILT    = 4'd1,
    ST_L1_LOAD = 4'd2,
    ST_L1_RUN  = 4'd3,
    ST_L1_CMT  = 4'd4,
    ST_L2_LOAD = 4'd5,
    ST_L2_RUN  = 4'd6,
    ST_L2_CMT  = 4'd7,
    ST_RO_LOAD = 4'd8,
    ST_RO_H2   = 4'd9,
    ST_OUT     = 4'd10;

  // 0. Root clock domain (4 FFs)
  reg [3:0] state;
  reg       en_r, tick_r;                    // the four registers on the ungated clock
  reg       wr_en_r, wr_en_r2;
  wire      en_q, tick_q, wr_en_q, wr_en_q2; // the same a few ns later (hold, rtl/neat_hold.v)
  neat_hold u_h_en   (.a(en_r),     .y(en_q));
  neat_hold u_h_tick (.a(tick_r),   .y(tick_q));
  neat_hold u_h_wr   (.a(wr_en_r),  .y(wr_en_q));
  neat_hold u_h_wr2  (.a(wr_en_r2), .y(wr_en_q2));
  reg       wr_v1, wr_v2, wr_v3;

  wire tick_take = (state == ST_IDLE) & tick_q;
  wire en_d      = reset | ev_valid | tick | tick_q | (state != ST_IDLE) | out_valid;
  wire wr_busy   = wr_en_q | wr_en_q2 | wr_v1 | wr_v2 | wr_v3;

  always @(posedge clk) begin
    en_r     <= en_d;
    wr_en_r  <= cfg_valid & ~reset;
    wr_en_r2 <= wr_en_r;
    if (reset)          tick_r <= 1'b0;
    else if (tick)      tick_r <= 1'b1;
    else if (tick_take) tick_r <= 1'b0;
  end

  assign cfg_ready = wr_en_q & (state == ST_IDLE);
  assign clk_req   = en_d | en_q | wr_busy;
  assign ev_ready  = (state == ST_IDLE) & en_q & ~tick_q & ~cfg_valid & ~wr_busy;
  wire   ev_take   = ev_valid & ev_ready & ev_ok;

  wire core_clk, wr_clk;
  `NEAT_ICG(u_icg_core, clk, en_q,            core_clk)
  `NEAT_ICG(u_icg_wr,   clk, reset | wr_busy, wr_clk)

  // ------------------------------------------------------------------ 1. Grouped Edge-Triggered FF Config Storage
  wire wr_take   = cfg_valid & cfg_ready;
  wire wr_is_win = (cfg_addr[15:9] == 7'd0) && (cfg_addr[8:4] < 5'd24);
  wire wr_is_ro  = (cfg_addr[15:7] == 9'h003) && (cfg_addr[6:0] < 7'd72);
  wire wr_is_sk  = (cfg_addr[15:6] == 10'h008) && (cfg_addr[5:0] < 6'd40);

  reg [3:0]  wr_word_q1;
  reg [31:0] wr_data_q1;
  reg [31:0] stage [0:15];
  reg [23:0] win_we_q1, win_we_q2;
  reg [4:0]  ro_we_q1,  ro_we_q2;
  reg [2:0]  sk_we_q1,  sk_we_q2;

  always @(posedge wr_clk) begin
    if (reset) begin
      wr_v1      <= 1'b0;
      wr_v2      <= 1'b0;
      wr_v3      <= 1'b0;
      wr_word_q1 <= 4'd0;
      wr_data_q1 <= 32'd0;
      win_we_q1  <= 24'd0; win_we_q2 <= 24'd0;
      ro_we_q1   <= 5'd0;  ro_we_q2  <= 5'd0;
      sk_we_q1   <= 3'd0;  sk_we_q2  <= 3'd0;
    end else begin
      wr_v1      <= wr_take;
      wr_v2      <= wr_v1;
      wr_v3      <= wr_v2;
      wr_word_q1 <= cfg_addr[3:0];
      wr_data_q1 <= cfg_data;
      if (wr_v1) stage[wr_word_q1] <= wr_data_q1;

      win_we_q2 <= win_we_q1;
      ro_we_q2  <= ro_we_q1;
      sk_we_q2  <= sk_we_q1;

      win_we_q1 <= 24'd0;
      ro_we_q1  <= 5'd0;
      sk_we_q1  <= 3'd0;
      if (wr_take) begin
        if (wr_is_win && (cfg_addr[3:0] == 4'hF)) begin
          win_we_q1[cfg_addr[8:4]] <= 1'b1;
        end else if (wr_is_ro) begin
          if ((cfg_addr[6:4] < 3'd4) && (cfg_addr[3:0] == 4'hF))
            ro_we_q1[cfg_addr[6:4]] <= 1'b1;
          else if (cfg_addr[6:0] == 7'd71)
            ro_we_q1[4] <= 1'b1;
        end else if (wr_is_sk) begin
          if ((cfg_addr[5:4] < 2'd2) && (cfg_addr[3:0] == 4'hF))
            sk_we_q1[cfg_addr[5:4]] <= 1'b1;
          else if (cfg_addr[5:0] == 6'd39)
            sk_we_q1[2] <= 1'b1;
        end
      end
    end
  end

  wire [319:0] stage_win320;     // 16 words x 5 weights x 4 bits: the low 4 bits of each 6-bit field of the image
  wire [511:0] stage_full512;
  wire [255:0] stage_half256;

  genvar gb, gw, gf;
  generate
    for (gw = 0; gw < 16; gw = gw + 1) begin : g_stpack
      for (gf = 0; gf < 5; gf = gf + 1) begin : g_f
        assign stage_win320[20 * gw + 4 * gf +: 4] = stage[gw][6 * gf +: 4];
      end
      assign stage_full512[32 * gw +: 32] = stage[gw];
    end
    for (gw = 0; gw < 8; gw = gw + 1) begin : g_stpack_h
      assign stage_half256[32 * gw +: 32] = stage[gw];
    end
  endgenerate

  wire [19:0] win_mem [0:383];   // 5 weights of 4 bits per word
  wire [31:0] ro_mem  [0:RO_WORDS-1];
  wire [31:0] sk_mem  [0:39];

  generate
    for (gb = 0; gb < 24; gb = gb + 1) begin : g_win_b
      wire b_gclk;
      reg [319:0] ffb;
      `NEAT_ICG(u_icg_wb, clk, win_we_q2[gb], b_gclk)
      always @(posedge b_gclk) ffb <= stage_win320;
      for (gw = 0; gw < 16; gw = gw + 1) begin : g_w
        assign win_mem[gb * 16 + gw] = ffb[20 * gw +: 20];
      end
    end

    for (gb = 0; gb < 4; gb = gb + 1) begin : g_ro_b
      wire b_gclk;
      reg [511:0] ffb;
      `NEAT_ICG(u_icg_rb, clk, ro_we_q2[gb], b_gclk)
      always @(posedge b_gclk) ffb <= stage_full512;
      for (gw = 0; gw < 16; gw = gw + 1) begin : g_w
        assign ro_mem[gb * 16 + gw] = ffb[32 * gw +: 32];
      end
    end
    begin : g_ro_b4
      wire b_gclk;
      reg [255:0] ffb;
      `NEAT_ICG(u_icg_rb4, clk, ro_we_q2[4], b_gclk)
      always @(posedge b_gclk) ffb <= stage_half256;
      for (gw = 0; gw < 8; gw = gw + 1) begin : g_w
        assign ro_mem[64 + gw] = ffb[32 * gw +: 32];
      end
    end

    for (gb = 0; gb < 2; gb = gb + 1) begin : g_sk_b
      wire b_gclk;
      reg [511:0] ffb;
      `NEAT_ICG(u_icg_sb, clk, sk_we_q2[gb], b_gclk)
      always @(posedge b_gclk) ffb <= stage_full512;
      for (gw = 0; gw < 16; gw = gw + 1) begin : g_w
        assign sk_mem[gb * 16 + gw] = ffb[32 * gw +: 32];
      end
    end
    begin : g_sk_b2
      wire b_gclk;
      reg [255:0] ffb;
      `NEAT_ICG(u_icg_sb2, clk, sk_we_q2[2], b_gclk)
      always @(posedge b_gclk) ffb <= stage_half256;
      for (gw = 0; gw < 8; gw = gw + 1) begin : g_w
        assign sk_mem[32 + gw] = ffb[32 * gw +: 32];
      end
    end
  endgenerate

  // Control registers and level-1 datapath clock gates
  reg [2:0]  fb_stg;       // 0..4 (5-cycle per-stage filterbank)
  reg [95:0] nz_pend;      // Shared nonzero delta mask (df:80b, dh1:96b, dh2:48b)

  // Stage 3 2-stage sign-magnitude delta pipeline (p1: ROM -> code_r; p2: 16-bit delta MAC)
  reg       p1_en, p1_is_l1, p1_sign;
  reg [6:0] p1_addr;
  reg [7:0] p1_mag;
  reg       p2_en, p2_is_l1, p2_sign;
  reg [7:0] p2_mag;

  // Stage 4 registered-weight and registered-delta pipeline (6 shared 9x8 multipliers)
  reg              ro_p_en, ro_p_mode;
  reg signed [8:0] ro_a;
  reg signed [7:0] ro_w0, ro_w1, ro_w2, ro_w3, ro_w4, ro_w5;

  wire filt_act = (state == ST_FILT);
  wire cmt_l1   = (state == ST_L1_CMT);
  wire cmt_l2   = (state == ST_L2_CMT);
  wire out_act  = (state == ST_OUT);

  wire ev_clk, mac_clk_l1, mac_clk_l2, hreg1_clk, hreg2_clk, ro_clk, out_clk;
  wire [4:0] fclk_s;

  wire mac_l1_en = reset | (en_q & ((p1_en &  p1_is_l1) | (p2_en &  p2_is_l1)));
  wire mac_l2_en = reset | (en_q & ((p1_en & ~p1_is_l1) | (p2_en & ~p2_is_l1)));

  `NEAT_ICG(u_icg_ev,     clk, reset | (en_q & (ev_take | tick_take)), ev_clk)
  `NEAT_ICG(u_icg_mac_l1, clk, mac_l1_en,                              mac_clk_l1)
  `NEAT_ICG(u_icg_mac_l2, clk, mac_l2_en,                              mac_clk_l2)
  `NEAT_ICG(u_icg_hreg1,  clk, reset | (en_q & cmt_l1),                hreg1_clk)
  `NEAT_ICG(u_icg_hreg2,  clk, reset | (en_q & cmt_l2),                hreg2_clk)
  `NEAT_ICG(u_icg_ro_c,   clk, reset | (en_q & ro_p_en),               ro_clk)
  `NEAT_ICG(u_icg_out,    clk, reset | (en_q & out_act),               out_clk)

  generate
    for (gb = 0; gb < 5; gb = gb + 1) begin : g_fclk
      wire fs_en = reset | (en_q & filt_act & (fb_stg == gb[2:0]));
      `NEAT_ICG(u_icg_fs, clk, fs_en, fclk_s[gb])
    end
  endgenerate

  // Helper functions
  function automatic signed [31:0] sext17_32;
    input signed [16:0] x;
    begin sext17_32 = {{15{x[16]}}, x}; end
  endfunction

  function automatic signed [31:0] sext24_32;
    input signed [23:0] x;
    begin sext24_32 = {{8{x[23]}}, x}; end
  endfunction

  function automatic signed [17:0] sat18_from19;
    input signed [18:0] x;
    begin
      if (x > 19'sd131071)       sat18_from19 = 18'sd131071;
      else if (x < -19'sd131072) sat18_from19 = -18'sd131072;
      else                       sat18_from19 = x[17:0];
    end
  endfunction

  function automatic signed [23:0] sat24_from32;
    input signed [31:0] x;
    begin
      if (x > 32'sd8388607)       sat24_from32 = 24'sd8388607;
      else if (x < -32'sd8388608) sat24_from32 = -24'sd8388608;
      else                        sat24_from32 = x[23:0];
    end
  endfunction

  function automatic [6:0] relu7_from_acc16;
    input signed [15:0] acc;
    reg [15:0] s;
    reg [11:0] r;
    begin
      if (acc[15] || (acc == Z16)) begin
        relu7_from_acc16 = 7'd0;
      end else begin
        s = {1'b0, acc[14:0]} + 16'd8;
        r = s[15:4];
        if (|r[11:7]) relu7_from_acc16 = 7'd127;
        else          relu7_from_acc16 = r[6:0];
      end
    end
  endfunction

  function automatic [6:0] lsb_idx96;
    input [95:0] m;
    integer b;
    reg found;
    begin
      lsb_idx96 = 7'd0;
      found = 1'b0;
      for (b = 0; b < 96; b = b + 1) begin
        if (!found && m[b]) begin
          lsb_idx96 = b[6:0];
          found = 1'b1;
        end
      end
    end
  endfunction

  // ------------------------------------------------------------------ 2. Stage 1: Event Frontend (ev_clk)
  reg [6:0] ev_ch_last;
  wire [6:0] ev_c   = (ev_take && (ev_ch < 7'd96)) ? ev_ch : ev_ch_last;
  wire [8:0] w_base = {ev_c, 2'b00};
  wire [19:0] win_g0 = win_mem[w_base + 9'd0];
  wire [19:0] win_g1 = win_mem[w_base + 9'd1];
  wire [19:0] win_g2 = win_mem[w_base + 9'd2];
  wire [19:0] win_g3 = win_mem[w_base + 9'd3];

  reg signed [17:0] acc_ev  [0:P-1];
  reg signed [17:0] snap_ev [0:P-1];
  integer ip;
  always @(posedge ev_clk) begin
    if (reset) begin
      ev_ch_last <= 7'd0;
      for (ip = 0; ip < P; ip = ip + 1) begin
        acc_ev[ip]  <= 18'sd0;
        snap_ev[ip] <= 18'sd0;
      end
    end else if (tick_take) begin
      for (ip = 0; ip < P; ip = ip + 1) begin
        snap_ev[ip] <= acc_ev[ip];
        acc_ev[ip]  <= 18'sd0;
      end
    end else if (ev_take) begin
      if (ev_ch < 7'd96) ev_ch_last <= ev_ch;
      for (ip = 0; ip < 5; ip = ip + 1) begin
        acc_ev[ip]      <= sat18_from19({acc_ev[ip][17],      acc_ev[ip]}      + $signed({{15{win_g0[4*ip+3]}}, win_g0[4*ip +: 4]}));
        acc_ev[5  + ip] <= sat18_from19({acc_ev[5  + ip][17], acc_ev[5  + ip]} + $signed({{15{win_g1[4*ip+3]}}, win_g1[4*ip +: 4]}));
        acc_ev[10 + ip] <= sat18_from19({acc_ev[10 + ip][17], acc_ev[10 + ip]} + $signed({{15{win_g2[4*ip+3]}}, win_g2[4*ip +: 4]}));
        acc_ev[15 + ip] <= sat18_from19({acc_ev[15 + ip][17], acc_ev[15 + ip]} + $signed({{15{win_g3[4*ip+3]}}, win_g3[4*ip +: 4]}));
      end
    end
  end

  // ------------------------------------------------------------------ 3. Stage 2: 5-Cycle Local Filterbank + Delta
  wire signed [8:0] df_w [0:D-1];
  wire [D-1:0]      df_nz;

  generate
    for (gb = 0; gb < P; gb = gb + 1) begin : g_fch
      neat_fch #(
        .K0(K0), .K1(K1), .K2(K2), .K3(K3), .K4(K4),
        .Q0(Q0), .Q1(Q1), .Q2(Q2), .Q3(Q3)
      ) u_fch (
        .fclk   (fclk_s),
        .reset  (reset),
        .snap_ev(snap_ev[gb]),
        .df0    (df_w[0 * P + gb]),
        .df1    (df_w[1 * P + gb]),
        .df2    (df_w[2 * P + gb]),
        .df3    (df_w[3 * P + gb]),
        .dnz0   (df_nz[0 * P + gb]),
        .dnz1   (df_nz[1 * P + gb]),
        .dnz2   (df_nz[2 * P + gb]),
        .dnz3   (df_nz[3 * P + gb])
      );
    end
  endgenerate

  // ------------------------------------------------------------------ 4. Stage 3: Lossless Delta-Event Trunk (96 L1 + 48 L2)
  reg [6:0]        h1_reg  [0:H1-1];
  reg signed [7:0] dh1_reg [0:H1-1];
  reg [H1-1:0]     dh1_nz;

  reg [6:0]        h2_reg  [0:H2-1];
  reg signed [7:0] dh2_reg [0:H2-1];
  reg [H2-1:0]     dh2_nz;

  wire        has_nz  = |nz_pend;
  wire [6:0]  cur_idx = lsb_idx96(nz_pend);
  wire [95:0] grant96 = nz_pend & (~nz_pend + 96'd1);

  // Operand-isolated delta fetch (skip branch runs in parallel with ST_L1_RUN)
  wire l1_fetch   = (state == ST_L1_RUN) & has_nz;
  wire l2_fetch   = (state == ST_L2_RUN) & has_nz;
  wire h2_fetch   = (state == ST_RO_H2)  & has_nz;

  wire [6:0] df_idx_s  = (l1_fetch && (cur_idx < D))  ? cur_idx : 7'd0;
  wire [6:0] dh1_idx_s = (l2_fetch && (cur_idx < H1)) ? cur_idx : 7'd0;
  wire [5:0] dh2_idx_s = (h2_fetch && (cur_idx < H2)) ? cur_idx[5:0] : 6'd0;

  wire signed [8:0] df_fetch  = l1_fetch ? df_w[df_idx_s]     : Z9;
  wire signed [7:0] dh1_fetch = l2_fetch ? dh1_reg[dh1_idx_s] : Z8;
  wire signed [7:0] dh2_fetch = h2_fetch ? dh2_reg[dh2_idx_s] : Z8;

  // Shared sign-magnitude conversion before broadcasting to L1 / L2 neuron arrays
  wire       df_sign  = df_fetch[8];
  wire [7:0] df_mag   = df_fetch[8]  ? (~df_fetch[7:0]  + 8'd1) : df_fetch[7:0];
  wire       dh1_sign = dh1_fetch[7];
  wire [7:0] dh1_mag  = {1'b0, dh1_fetch[7] ? (~dh1_fetch[6:0] + 7'd1) : dh1_fetch[6:0]};

  // L1 (96 atomic persistent neurons) & L2 (48 atomic persistent neurons)
  wire       rom_en_l1 = p1_en &  p1_is_l1;
  wire       rom_en_l2 = p1_en & ~p1_is_l1;
  wire       mac_en_l1 = p2_en &  p2_is_l1;
  wire       mac_en_l2 = p2_en & ~p2_is_l1;

  wire [6:0] addr_l1   = rom_en_l1 ? p1_addr : 7'd0;
  wire [6:0] addr_l2   = rom_en_l2 ? p1_addr : 7'd0;
  wire       sign_l1   = mac_en_l1 & p2_sign;
  wire       sign_l2   = mac_en_l2 & p2_sign;
  wire [7:0] mag_l1    = mac_en_l1 ? p2_mag  : 8'd0;
  wire [7:0] mag_l2    = mac_en_l2 ? p2_mag  : 8'd0;

  wire [96*16-1:0] acc1_flat;
  wire [48*16-1:0] acc2_flat;

  neat_trunk_l1 u_trunk_l1 (
    .mac_clk (mac_clk_l1),
    .reset   (reset),
    .rom_en  (rom_en_l1),
    .mac_en  (mac_en_l1),
    .rom_addr(addr_l1),
    .d_sign  (sign_l1),
    .d_mag   (mag_l1),
    .acc_flat(acc1_flat)
  );

  neat_trunk_l2 u_trunk_l2 (
    .mac_clk (mac_clk_l2),
    .reset   (reset),
    .rom_en  (rom_en_l2),
    .mac_en  (mac_en_l2),
    .rom_addr(addr_l2),
    .d_sign  (sign_l2),
    .d_mag   (mag_l2),
    .acc_flat(acc2_flat)
  );

  // Operand-isolated ReLU and delta computation (active on 1 commit cycle/bin per layer)
  wire [6:0]        h1_new   [0:H1-1];
  wire signed [7:0] dh1_new  [0:H1-1];
  wire [H1-1:0]     dh1_nz_w;
  wire [6:0]        h2_new   [0:H2-1];
  wire signed [7:0] dh2_new  [0:H2-1];
  wire [H2-1:0]     dh2_nz_w;

  generate
    for (gb = 0; gb < H1; gb = gb + 1) begin : g_relu1
      wire signed [15:0] acc_k = acc1_flat[16 * gb +: 16];
      wire signed [15:0] r_in  = cmt_l1 ? acc_k : Z16;
      wire [6:0]         rn    = relu7_from_acc16(r_in);
      wire [6:0]         ro    = cmt_l1 ? h1_reg[gb] : 7'd0;
      assign h1_new[gb]   = rn;
      assign dh1_new[gb]  = $signed({1'b0, rn}) - $signed({1'b0, ro});
      assign dh1_nz_w[gb] = (rn != ro);
    end
    for (gb = 0; gb < H2; gb = gb + 1) begin : g_relu2
      wire signed [15:0] acc_k = acc2_flat[16 * gb +: 16];
      wire signed [15:0] r_in  = cmt_l2 ? acc_k : Z16;
      wire [6:0]         rn    = relu7_from_acc16(r_in);
      wire [6:0]         ro    = cmt_l2 ? h2_reg[gb] : 7'd0;
      assign h2_new[gb]   = rn;
      assign dh2_new[gb]  = $signed({1'b0, rn}) - $signed({1'b0, ro});
      assign dh2_nz_w[gb] = (rn != ro);
    end
  endgenerate

  integer ih;
  always @(posedge hreg1_clk) begin
    if (reset) begin
      for (ih = 0; ih < H1; ih = ih + 1) begin
        h1_reg[ih]  <= 7'd0;
        dh1_reg[ih] <= Z8;
      end
      dh1_nz <= {H1{1'b0}};
    end else if (cmt_l1) begin
      for (ih = 0; ih < H1; ih = ih + 1) begin
        h1_reg[ih]  <= h1_new[ih];
        dh1_reg[ih] <= dh1_new[ih];
        dh1_nz[ih]  <= dh1_nz_w[ih];
      end
    end
  end

  always @(posedge hreg2_clk) begin
    if (reset) begin
      for (ih = 0; ih < H2; ih = ih + 1) begin
        h2_reg[ih]  <= 7'd0;
        dh2_reg[ih] <= Z8;
      end
      dh2_nz <= {H2{1'b0}};
    end else if (cmt_l2) begin
      for (ih = 0; ih < H2; ih = ih + 1) begin
        h2_reg[ih]  <= h2_new[ih];
        dh2_reg[ih] <= dh2_new[ih];
        dh2_nz[ih]  <= dh2_nz_w[ih];
      end
    end
  end

  // Stage 4: delta readout, folded skip, and output filter
  // Fetch weights before pipeline FF so ro_a and ro_w0..5 launch together into 6 multipliers
  wire [3:0] h2_w_idx = h2_fetch ? dh2_idx_s[5:2] : 4'd0;
  wire [1:0] h2_b_sel = h2_fetch ? dh2_idx_s[1:0] : 2'd0;
  wire [31:0] wd0x_w = ro_mem[0 * H2W + h2_w_idx];
  wire [31:0] wd0y_w = ro_mem[1 * H2W + h2_w_idx];
  wire [31:0] wd3x_w = ro_mem[2 * H2W + h2_w_idx];
  wire [31:0] wd3y_w = ro_mem[3 * H2W + h2_w_idx];
  wire [31:0] wd5x_w = ro_mem[4 * H2W + h2_w_idx];
  wire [31:0] wd5y_w = ro_mem[5 * H2W + h2_w_idx];

  wire [4:0] sk_w_idx = l1_fetch ? df_idx_s[6:2] : 5'd0;
  wire [1:0] sk_b_sel = l1_fetch ? df_idx_s[1:0] : 2'd0;
  wire [31:0] wskx_w  = sk_mem[sk_w_idx];
  wire [31:0] wsky_w  = sk_mem[6'd20 + sk_w_idx];

  // 6 shared 9x8 multipliers driven from pipeline FFs ro_a and ro_w0..5
  wire signed [16:0] mp0 = ro_a * ro_w0;
  wire signed [16:0] mp1 = ro_a * ro_w1;
  wire signed [16:0] mp2 = ro_a * ro_w2;
  wire signed [16:0] mp3 = ro_a * ro_w3;
  wire signed [16:0] mp4 = ro_a * ro_w4;
  wire signed [16:0] mp5 = ro_a * ro_w5;

  // Persistent delta accumulators (cleared on reset only)
  reg signed [23:0] d0_x, d0_y, d3_x, d3_y, d5_x, d5_y, b_x, b_y;
  reg signed [23:0] l3_x, l3_y, l5_x, l5_y, lhp_x, lhp_y;
  reg [RK3-1:0]     r3_x, r3_y;
  reg [RK5-1:0]     r5_x, r5_y;
  reg [KHP-1:0]     rhp_x, rhp_y;
  reg signed [23:0] out_x_r, out_y_r;

  always @(posedge ro_clk) begin
    if (reset) begin
      d0_x <= Z24; d0_y <= Z24;
      d3_x <= Z24; d3_y <= Z24;
      d5_x <= Z24; d5_y <= Z24;
      b_x  <= Z24; b_y  <= Z24;
    end else if (ro_p_en && !ro_p_mode) begin
      d0_x <= sat24_from32(sext24_32(d0_x) + sext17_32(mp0));
      d0_y <= sat24_from32(sext24_32(d0_y) + sext17_32(mp1));
      d3_x <= sat24_from32(sext24_32(d3_x) + sext17_32(mp2));
      d3_y <= sat24_from32(sext24_32(d3_y) + sext17_32(mp3));
      d5_x <= sat24_from32(sext24_32(d5_x) + sext17_32(mp4));
      d5_y <= sat24_from32(sext24_32(d5_y) + sext17_32(mp5));
    end else if (ro_p_en && ro_p_mode) begin
      b_x  <= sat24_from32(sext24_32(b_x) + sext17_32(mp0));
      b_y  <= sat24_from32(sext24_32(b_y) + sext17_32(mp1));
    end
  end

  // Operand-isolated 1-cycle/bin output filter
  wire signed [23:0] od0x = out_act ? d0_x  : Z24;
  wire signed [23:0] od0y = out_act ? d0_y  : Z24;
  wire signed [23:0] od3x = out_act ? d3_x  : Z24;
  wire signed [23:0] od3y = out_act ? d3_y  : Z24;
  wire signed [23:0] od5x = out_act ? d5_x  : Z24;
  wire signed [23:0] od5y = out_act ? d5_y  : Z24;
  wire signed [23:0] obx  = out_act ? b_x   : Z24;
  wire signed [23:0] oby  = out_act ? b_y   : Z24;
  wire signed [23:0] ol3x = out_act ? l3_x  : Z24;
  wire signed [23:0] ol3y = out_act ? l3_y  : Z24;
  wire signed [23:0] ol5x = out_act ? l5_x  : Z24;
  wire signed [23:0] ol5y = out_act ? l5_y  : Z24;
  wire signed [23:0] olhx = out_act ? lhp_x : Z24;
  wire signed [23:0] olhy = out_act ? lhp_y : Z24;
  wire [RK3-1:0]     or3x = out_act ? r3_x  : {RK3{1'b0}};
  wire [RK3-1:0]     or3y = out_act ? r3_y  : {RK3{1'b0}};
  wire [RK5-1:0]     or5x = out_act ? r5_x  : {RK5{1'b0}};
  wire [RK5-1:0]     or5y = out_act ? r5_y  : {RK5{1'b0}};
  wire [KHP-1:0]     orhx = out_act ? rhp_x : {KHP{1'b0}};
  wire [KHP-1:0]     orhy = out_act ? rhp_y : {KHP{1'b0}};

  wire signed [31:0] dd3x = sext24_32(od3x) - sext24_32(ol3x) + $signed({{(32-RK3){1'b0}}, or3x});
  wire signed [31:0] dd3y = sext24_32(od3y) - sext24_32(ol3y) + $signed({{(32-RK3){1'b0}}, or3y});
  wire signed [23:0] nl3x = sat24_from32(sext24_32(ol3x) + (dd3x >>> RK3));
  wire signed [23:0] nl3y = sat24_from32(sext24_32(ol3y) + (dd3y >>> RK3));

  wire signed [31:0] dd5x = sext24_32(od5x) - sext24_32(ol5x) + $signed({{(32-RK5){1'b0}}, or5x});
  wire signed [31:0] dd5y = sext24_32(od5y) - sext24_32(ol5y) + $signed({{(32-RK5){1'b0}}, or5y});
  wire signed [23:0] nl5x = sat24_from32(sext24_32(ol5x) + (dd5x >>> RK5));
  wire signed [23:0] nl5y = sat24_from32(sext24_32(ol5y) + (dd5y >>> RK5));

  wire signed [23:0] totx = sat24_from32(sext24_32(od0x) + sext24_32(nl3x) + sext24_32(nl5x) + sext24_32(obx));
  wire signed [23:0] toty = sat24_from32(sext24_32(od0y) + sext24_32(nl3y) + sext24_32(nl5y) + sext24_32(oby));

  wire signed [31:0] ddhx = sext24_32(totx) - sext24_32(olhx) + $signed({{(32-KHP){1'b0}}, orhx});
  wire signed [31:0] ddhy = sext24_32(toty) - sext24_32(olhy) + $signed({{(32-KHP){1'b0}}, orhy});
  wire signed [23:0] nlhx = sat24_from32(sext24_32(olhx) + (ddhx >>> KHP));
  wire signed [23:0] nlhy = sat24_from32(sext24_32(olhy) + (ddhy >>> KHP));

  always @(posedge out_clk) begin
    if (reset) begin
      l3_x  <= Z24; l3_y  <= Z24; r3_x  <= {RK3{1'b0}}; r3_y  <= {RK3{1'b0}};
      l5_x  <= Z24; l5_y  <= Z24; r5_x  <= {RK5{1'b0}}; r5_y  <= {RK5{1'b0}};
      lhp_x <= Z24; lhp_y <= Z24; rhp_x <= {KHP{1'b0}}; rhp_y <= {KHP{1'b0}};
      out_x_r <= Z24; out_y_r <= Z24;
    end else if (out_act) begin
      l3_x <= nl3x; r3_x <= dd3x[RK3-1:0];
      l3_y <= nl3y; r3_y <= dd3y[RK3-1:0];
      l5_x <= nl5x; r5_x <= dd5x[RK5-1:0];
      l5_y <= nl5y; r5_y <= dd5y[RK5-1:0];
      if (KHP > 0) begin
        lhp_x   <= nlhx; rhp_x <= ddhx[KHP-1:0];
        lhp_y   <= nlhy; rhp_y <= ddhy[KHP-1:0];
        out_x_r <= sat24_from32(sext24_32(totx) - sext24_32(nlhx));
        out_y_r <= sat24_from32(sext24_32(toty) - sext24_32(nlhy));
      end else begin
        out_x_r <= totx;
        out_y_r <= toty;
      end
    end
  end

  // 6. Control FSM (core_clk)
  always @(posedge core_clk) begin
    if (reset) begin
      state     <= ST_IDLE;
      fb_stg    <= 3'd0;
      nz_pend   <= 96'd0;
      p1_en     <= 1'b0; p1_is_l1 <= 1'b0; p1_addr <= 7'd0; p1_sign <= 1'b0; p1_mag <= 8'd0;
      p2_en     <= 1'b0; p2_is_l1 <= 1'b0; p2_sign <= 1'b0; p2_mag  <= 8'd0;
      ro_p_en   <= 1'b0; ro_p_mode <= 1'b0;
      ro_a      <= Z9;
      ro_w0 <= Z8; ro_w1 <= Z8; ro_w2 <= Z8; ro_w3 <= Z8; ro_w4 <= Z8; ro_w5 <= Z8;
      out_valid <= 1'b0;
    end else begin
      out_valid <= 1'b0;
      p1_en     <= 1'b0;
      p2_en     <= p1_en;
      p2_is_l1  <= p1_is_l1;
      if (p1_en) begin
        p2_sign <= p1_sign;
        p2_mag  <= p1_mag;
      end else if (p2_en) begin
        p2_sign <= 1'b0;
        p2_mag  <= 8'd0;
      end

      ro_p_en <= 1'b0;
      if (ro_p_en) begin
        ro_a  <= Z9;
        ro_w0 <= Z8; ro_w1 <= Z8; ro_w2 <= Z8; ro_w3 <= Z8; ro_w4 <= Z8; ro_w5 <= Z8;
      end

      case (state)
        ST_IDLE: begin
          if (tick_take) begin
            fb_stg <= 3'd0;
            state  <= ST_FILT;
          end
        end

        ST_FILT: begin
          if (fb_stg == 3'd4) begin
            fb_stg <= 3'd0;
            state  <= ST_L1_LOAD;
          end else begin
            fb_stg <= fb_stg + 3'd1;
          end
        end

        ST_L1_LOAD: begin
          if (|df_nz) begin
            nz_pend <= {{(96-D){1'b0}}, df_nz};
            state   <= ST_L1_RUN;
          end else begin
            state   <= ST_OUT;
          end
        end

        ST_L1_RUN: begin
          if (has_nz) begin
            p1_en     <= 1'b1;
            p1_is_l1  <= 1'b1;
            p1_addr   <= df_idx_s;
            p1_sign   <= df_sign;
            p1_mag    <= df_mag;
            // Fold delta skip update (b_x, b_y) into ST_L1_RUN
            ro_p_en   <= 1'b1;
            ro_p_mode <= 1'b1;
            ro_a      <= df_fetch;
            ro_w0     <= wskx_w[8 * sk_b_sel +: 8];
            ro_w1     <= wsky_w[8 * sk_b_sel +: 8];
            ro_w2     <= Z8; ro_w3 <= Z8; ro_w4 <= Z8; ro_w5 <= Z8;
            nz_pend   <= nz_pend & ~grant96;
          end else if (!p1_en) begin
            state <= ST_L1_CMT;
          end
        end

        ST_L1_CMT: begin
          state <= ST_L2_LOAD;
        end

        ST_L2_LOAD: begin
          if (|dh1_nz) begin
            nz_pend <= dh1_nz;
            state   <= ST_L2_RUN;
          end else begin
            state   <= ST_OUT;
          end
        end

        ST_L2_RUN: begin
          if (has_nz) begin
            p1_en    <= 1'b1;
            p1_is_l1 <= 1'b0;
            p1_addr  <= dh1_idx_s;
            p1_sign  <= dh1_sign;
            p1_mag   <= dh1_mag;
            nz_pend  <= nz_pend & ~grant96;
          end else if (!p1_en) begin
            state <= ST_L2_CMT;
          end
        end

        ST_L2_CMT: begin
          state <= ST_RO_LOAD;
        end

        ST_RO_LOAD: begin
          if (|dh2_nz) begin
            nz_pend <= {{(96-H2){1'b0}}, dh2_nz};
            state   <= ST_RO_H2;
          end else begin
            state   <= ST_OUT;
          end
        end

        ST_RO_H2: begin
          if (has_nz) begin
            ro_p_en   <= 1'b1;
            ro_p_mode <= 1'b0;
            ro_a      <= {dh2_fetch[7], dh2_fetch};
            ro_w0     <= wd0x_w[8 * h2_b_sel +: 8];
            ro_w1     <= wd0y_w[8 * h2_b_sel +: 8];
            ro_w2     <= wd3x_w[8 * h2_b_sel +: 8];
            ro_w3     <= wd3y_w[8 * h2_b_sel +: 8];
            ro_w4     <= wd5x_w[8 * h2_b_sel +: 8];
            ro_w5     <= wd5y_w[8 * h2_b_sel +: 8];
            nz_pend   <= nz_pend & ~grant96;
          end else begin
            state     <= ST_OUT;
          end
        end

        ST_OUT: begin
          out_valid <= 1'b1;
          state     <= ST_IDLE;
        end

        default: state <= ST_IDLE;
      endcase
    end
  end

  assign out_x = {{8{out_x_r[23]}}, out_x_r};
  assign out_y = {{8{out_y_r[23]}}, out_y_r};
endmodule
