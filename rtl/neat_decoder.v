`timescale 1ns/1ps
`include "neat_config.vh"       // generated: the constants of both parts (NEAT_... spiking, NEAT_FB_... filter bank)
`include "neat_weights.vh"      // generated: the hardwired weights of both parts (neat_rom; neat_trunk_l1, neat_trunk_l2)
// NEAT Open Hardware Challenge: hybrid decoder. Two decoders of different kinds see the same events, and their
// read-outs, fitted together (pipeline/hybrid_export.py), add up to one output:
//
//   u_fb   rtl/neat_fb.v    filter bank and a two-layer network with power-of-two weights. The circuit is the one of
//                           smallwave's entry SNN-FB (rtl/hyb_fb.v), with the neuron adder of Akshobhya's entry
//                           "SNN-FB, lower power"; the network and its training are those of J.d'Arc's entry
//                           GamAM-MLP (all three Apache-2.0). What is whose, and what is ours, is listed at the top
//                           of that file.
//   u_snn  rtl/neat_snn.v   sparse recurrent spiking networks with one clock gate per neuron (our first entry)
//
//   out_x = out_x(u_fb) + ((out_x(u_snn) <<< 2) >>> QX)        out_y = out_y(u_fb) + ((out_y(u_snn) <<< 2) >>> QY)
//
// QX and QY (0..15) belong to the session's image: they put the read-out weights of both parts on one scale (the
// spiking part's output times 4 down to 1/8192).
// Bit-exact with pipeline/hybrid_model.py.
//
// Events. An event is taken in a cycle in which both parts are ready (ev_ok of each part is the other's ev_ready);
// both see ev_valid and the tick directly, so both wake up together.
//
// Output. Each part computes its bin on its own and pulses its out_valid. The spiking part's output is only valid in
// that cycle and is captured here (one clock pulse per bin); the filter-bank part holds its output in registers. One
// cycle after the later of the two pulses this module pulses out_valid with the sum.
//
// Configuration words (32 bits, each in its own range of addresses):
//   0x0000 .. 0x03ff   the filter-bank part, at its own addresses (input projection, read-out)
//   0x0400 .. 0x07ff   the spiking part, its word a at 0x0400 + a (bias row, read-out)
//   0x0800             QX in bits 3..0, QY in bits 11..8
// A word of the spiking part or of this module is taken in one cycle; the filter-bank part sets cfg_ready itself.
`ifndef NEAT_ICG
`ifdef NEAT_SYNTH
  `define NEAT_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
`endif
module neat_decoder (
  input  wire        clk,
  input  wire        reset,       // synchronous, active high
  input  wire        cfg_valid,
  output wire        cfg_ready,
  input  wire [15:0] cfg_addr,
  input  wire [31:0] cfg_data,
  input  wire        ev_valid,
  output wire        ev_ready,
  input  wire [6:0]  ev_ch,       // 0..95
  input  wire        tick,        // one-cycle pulse after the last event of the bin
  output wire        out_valid,   // one cycle per bin
  output wire [31:0] out_x,
  output wire [31:0] out_y,
  output wire        clk_req      // 0: the clock may be stopped
);
  localparam integer SB = `NEAT_WB + 17;                           // bits of the spiking part's output

  // ------------------------------------------------------------------ configuration
  wire sel_fb = (cfg_addr[15:10] == 6'd0);
  wire sel_sn = (cfg_addr[15:10] == 6'd1);
  wire sel_q  = (cfg_addr == 16'h0800);
  wire fb_cfg_ready;
  assign cfg_ready = sel_fb ? fb_cfg_ready : 1'b1;
  wire q_clk;
  `NEAT_ICG(u_icg_q, clk, cfg_valid & sel_q, q_clk)
  reg [3:0] qx, qy;
  always @(posedge q_clk) begin qx <= cfg_data[3:0]; qy <= cfg_data[11:8]; end

  // ------------------------------------------------------------------ the two parts
  wire        fb_ev_ready, sn_ev_ready, fb_ov, sn_ov, fb_req, sn_req, sn_cfg_ready;
  wire [31:0] fb_x, fb_y, sn_x, sn_y;
  neat_fb u_fb (
    .clk(clk), .reset(reset),
    .cfg_valid(cfg_valid & sel_fb), .cfg_ready(fb_cfg_ready), .cfg_addr(cfg_addr), .cfg_data(cfg_data),
    .ev_valid(ev_valid), .ev_ok(sn_ev_ready), .ev_ready(fb_ev_ready), .ev_ch(ev_ch), .tick(tick),
    .out_valid(fb_ov), .out_x(fb_x), .out_y(fb_y), .clk_req(fb_req));
  neat_snn u_snn (
    .clk(clk), .reset(reset),
    .cfg_valid(cfg_valid & sel_sn), .cfg_ready(sn_cfg_ready), .cfg_addr({6'd0, cfg_addr[9:0]}), .cfg_data(cfg_data),
    .ev_valid(ev_valid), .ev_ok(fb_ev_ready), .ev_ready(sn_ev_ready), .ev_ch(ev_ch), .tick(tick),
    .out_valid(sn_ov), .out_x(sn_x), .out_y(sn_y), .clk_req(sn_req));
  assign ev_ready = fb_ev_ready & sn_ev_ready;

  // ------------------------------------------------------------------ the output of a bin
  reg  fb_done, sn_done, ov;
  wire both = (fb_done | fb_ov) & (sn_done | sn_ov);              // the later of the two parts has its output now
  always @(posedge clk) begin
    if (reset) begin fb_done <= 1'b0; sn_done <= 1'b0; ov <= 1'b0; end
    else begin
      ov <= both;
      if (both) begin fb_done <= 1'b0; sn_done <= 1'b0; end
      else begin
        if (fb_ov) fb_done <= 1'b1;
        if (sn_ov) sn_done <= 1'b1;
      end
    end
  end
  wire cap_clk;
  `NEAT_ICG(u_icg_cap, clk, reset | sn_ov, cap_clk)
  reg signed [SB-1:0] sx_q, sy_q;
  always @(posedge cap_clk) begin
    if (reset) begin sx_q <= {SB{1'b0}}; sy_q <= {SB{1'b0}}; end
    else begin sx_q <= sn_x[SB-1:0]; sy_q <= sn_y[SB-1:0]; end
  end
  wire signed [SB+1:0] sx_w = {sx_q, 2'b00};
  wire signed [SB+1:0] sy_w = {sy_q, 2'b00};
  wire signed [SB+1:0] sx_s = sx_w >>> qx;
  wire signed [SB+1:0] sy_s = sy_w >>> qy;
  assign out_x = fb_x + {{(30-SB){sx_s[SB+1]}}, sx_s};
  assign out_y = fb_y + {{(30-SB){sy_s[SB+1]}}, sy_s};
  assign out_valid = ov;
  assign clk_req = fb_req | sn_req | fb_done | sn_done | ov;
endmodule
