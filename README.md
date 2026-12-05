# MASIHA: a sparse spiking decoder with one clock gate per neuron

> **MASIHA_v2, work in progress.** The Verilog, the pipeline and the generated files of this repository are the
> hybrid decoder: the filter-bank network of J.d'Arc's entry (`rtl/neat_fb.v`, Apache-2.0) beside two of the spiking
> networks of our first entry (`rtl/neat_snn.v`), under one read-out (`rtl/neat_decoder.v`,
> `pipeline/hybrid_export.py`). The text below still describes the first entry
> ([MASIHA](https://github.com/aminyld/MASIHA), commit `c5b35c0`) and is being rewritten.

Entry of team MASIHA to the [NEAT Open Hardware Challenge](https://www.neat-symposium.org/Challenge/). The circuit
decodes two-dimensional finger velocity from the spikes of 96 electrodes. It is digital Verilog for the SkyWater
130 nm process, placed and routed once for the three recording sessions of the challenge.

| | baseline of the organisers | this design |
|---|---|---|
| test R², mean of the three sessions | 0.7259 | 0.7383 |
| average power | 5.99 µW | 3.66 µW |
| energy per 4 ms bin | 24.0 nJ | 14.6 nJ |
| hidden neurons | 256 | 288 |
| nonzero hidden weights | 56 900 | 13 800 |

The baseline's numbers are the organisers' measurements. Ours are the integer model's accuracy and a power
measurement we made with the challenge's scripts and newer tool versions (section 5). The organisers' evaluation
gives the official numbers.

![The routed core](docs/masiha_core_sky130.png)

*The routed core, 2.41 mm x 2.42 mm, sky130. Metal 1 blue, metal 2 violet, metal 3 teal, metal 4 orange, metal 5
yellow.*

## 1. Introduction

The challenge asks for the most accurate decoder that draws at most 10 µW. The circuit receives the spikes of 96
electrodes in the cortex of a monkey, one event per spike, and gives the x and y velocity of its finger every
4 ms. The score is the test R² averaged over three sessions, and the power is measured on the routed circuit.

The organisers published a baseline: two small recurrent spiking networks whose weights are hardwired as logic.
It scores 0.7259 at 5.99 µW. A new entry becomes a record in one of two ways: a score at least 0.01 higher, or
at least the record's score at no more than 90 % of its power.

This design goes after both. It keeps the baseline's kind of network and changes four things:

1. three networks of 96 neurons in place of two of 128, each trained for twice as many steps;
2. hidden weights on a coarse grid, three quarters of them zero;
3. one clock gate per neuron, so that a membrane register is clocked only in the cycles that change it;
4. read-out weights of 12 bits in place of 8.

The first and the last raise the score to 0.7383. The second and the third cut the power to 3.66 µW in our
measurement, 39 % below the baseline.

## 2. Background

**The task.** The recordings are those of O'Doherty et al., *Nonhuman primate reaching with multichannel
sensorimotor cortex electrophysiology* (Zenodo record 583331). The challenge uses three sessions of the monkey
Indy: indy_20160622_01, indy_20160630_01 and indy_20170131_02. The spikes are binned at 4 ms. The last part of a
session is its test block, and the score of a session is the R² between the decoded and the true velocity over
that block.

**The interface.** The circuit sees one event per spike (a channel number from 0 to 95) and one tick at the end of
each bin. It answers with two signed numbers. It may ask for its clock to be stopped between bins (`clk_req`), and
the power measurement honours that: an idle circuit costs leakage only. A design therefore pays for each event it
processes and for whatever stays powered.

**The fixed flow.** Everything after the Verilog is fixed by the organisers: LibreLane with the standard cells of
`sky130_fd_sc_hd`, a clock period and a utilisation that the entry declares, timing met at nine corners, and power
computed by OpenSTA at the typical corner (1.8 V, 25 °C) from a gate-level simulation of the first 5000 test bins
with the extracted wires. The supply voltage and the cell library are not choices.

**The network family.** A leaky integrate-and-fire neuron holds a 14-bit membrane. An input event or a spike of
another neuron adds an 8-bit weight to it. At the end of a bin the membrane leaks by a shift, and a neuron whose
membrane is at least 256 fires and is reset. Leaky integrators with three time constants low-pass the spikes of
the hidden neurons, and a linear read-out of these integrators gives the velocity, followed by a high-pass. All
of it is integer arithmetic, so a Python model of the integers can stand in for the circuit. The Verilog is checked
against that model bin by bin.

## 3. Baseline

The baseline (`submissions/baseline/` of the challenge repository, Apache-2.0) is the starting point of this
design. Its circuit, its training code and its scripts are the organisers'.

- Two recurrent networks ("members") of 128 neurons, trained side by side for 1500 steps and summed by one
  read-out.
- Hidden weights are integers from -127 to 127. They are the same for the three sessions and are hardwired: every
  neuron has a small ROM column built from NOR and NAND gates, selected by two one-hot row codes.
- One adder per neuron does every update. The bias row and the read-out weights differ per session and sit in
  flip-flops that are loaded before the measurement.
- Clock gating: the core is clocked only while a bin is being processed, and each member's membranes have one
  clock gate.
- 0.7259 at 5.99 µW, with 260 250 cells in the organisers' layout.

Three observations about it shaped our changes. Its 8-bit read-out weights cost accuracy: on an ordinary pair of
seeds the quantised read-out scores 0.009 to 0.022 below the unquantised one. Its training stops early: a member
of 96 neurons scores 0.698 alone after 1500 steps and 0.712 after 3000. And every input event selects a weight
row and clocks all 128 membranes of a member, whether their weights in that row matter or not.

## 4. Proposed design

### 4.1 Overview

| | baseline | this design |
|---|---|---|
| hidden layer | 2 members of 128 neurons, trained side by side | 3 members of 96 neurons, each trained in a run of its own |
| training steps | 1500 | 3000 |
| hidden weights | integers from -127 to 127 | multiples of 16, three quarters of every matrix zero |
| membrane clock | one clock gate per member | one clock gate per neuron |
| read-out weights | 8 bits | 12 bits |
| read-out fit | ridge on the integrators' responses, penalty 1.0 | ridge on the responses after the output high-pass, penalty 0.3 |
| configuration image | 448 words | 936 words |

### 4.2 Sparse weights on a coarse grid

During training (`pipeline/snn_train.py --w_step 16 --sparsity 0.75`) the hidden weights are rounded to multiples
of 16, and the smallest weights of every matrix are set to zero. Their share rises to three quarters over the
first 70 % of the steps, so the network learns around the zeros. The weights that remain are large: 80, 96, 112
or 127 with either sign. (The grid's largest value is 128. The circuit holds it as 127, the limit of its 8-bit
weights, and the integer model and all our numbers use 127.)

In the circuit a zero weight is a missing gate. The ROM columns shrink from 137 000 cells to 31 000.

### 4.3 One clock gate per neuron

A weight of zero does not change a membrane. So each neuron gets its own clock gate (`rtl/neat_decoder.v`), and
the gate stays closed in every cycle that would leave the membrane as it is:

- for a weight row, when the neuron's weight in that row is zero;
- for the bias row, when its bias byte is zero;
- for the leak cycle, while the membrane is between 0 and 2^K1 - 1. Then the leak shift gives zero and the neuron
  cannot fire.

In those cycles the neuron's adder does not see the bias or leak select either, so its logic stays quiet. With
three quarters of the weights zero, an event now clocks about a quarter of the membranes. The function is
unchanged: the Verilog gives the outputs of the integer model bit for bit.

The sparsity and the gate depend on each other. With dense weights nearly every neuron has a nonzero weight in
every row, and a gate per neuron would only add clock load.

### 4.4 Training and read-out

Each member is trained alone for 3000 steps with its own seed, and the pipeline joins the three members
(`pipeline/export.py`). The read-out is a ridge regression on the integrators' responses after the output
high-pass, with 12-bit weights. With 12 bits the integer circuit scores the same as the unquantised read-out.

The pipeline is deterministic. Run again on the same computer it gives the same weights, and on that computer the
baseline's own pipeline reproduces the organisers' `model.pt` bit for bit.

### 4.5 What was chosen on the test block

The rules (section 5) allow choices made on the test block. These are ours:

- The seeds. A pool of 16 members with the seeds 1 to 16 was trained, and the design uses the best of the 560
  triples: the seeds 1, 8 and 9. 559 of the 560 triples score above the baseline's 0.7259.
- The number of training steps, 3000, chosen with the test block in view on an earlier dense design.
- The share of zeros and the grid of 16, chosen from the table in section 6.2, which is test R² of one seed pair.

The ridge penalty of 0.3 was chosen on the validation block.

## 5. Results

### 5.1 Accuracy

| session | test R² | hidden spikes per bin | clock cycles per bin (first 5000 bins) |
|---|---|---|---|
| indy_20160622_01 | 0.7794 | 14.0 | 43.5 |
| indy_20160630_01 | 0.6653 | 10.4 | 32.0 |
| indy_20170131_02 | 0.7701 | 12.5 | 32.7 |
| **mean** | **0.7383** | | |

The test R² is that of the integer model (`pipeline/snn_m2.py`) over the whole test blocks. What we checked:

- The Verilog equals the integer model. `tb/run_rtl.sh` on `test_full.hex`: indy_20160630_01 (107 444 bins) and
  indy_20170131_02 (52 116 bins) in full, every bin in time, 0 bins differ. Of indy_20160622_01 the first 38 000 of
  132 745 bins were simulated: 0 bins differ.
- The routed netlist equals the Verilog. On the 5000 measured bins of indy_20160622_01 the routed circuit with its
  cell delays gives the outputs, latencies and output times of the Verilog.
- Without input the decoder says nothing: on 5000 bins without events the integer model's R² is -0.002, -0.005
  and -0.001.
- `evaluate/subm.py --check` accepts the repository.

Not done: the rest of indy_20160622_01 in Verilog, and the synthesis view with LibreLane's Yosys on the whole
test blocks.

### 5.2 Layout

We ran the challenge's `flow/harden.sh` at the declared 20 % utilisation in the IIC-OSIC-TOOLS container. Its tools
are not the pinned versions: LibreLane 3.1.0.dev3 (pinned: 3.0.16) with OpenROAD 26Q1, open_pdks `1689ac3` (pinned:
`8afc834`) and a slightly older Icarus Verilog.

| | |
|---|---|
| die | 2.41 mm x 2.42 mm (5.82 mm²) |
| standard cells, without tap and fill cells | 161 396 (limit 300 000) |
| of them | 88 373 gates, 27 665 flip-flops, 31 584 timing-repair buffers, 6 044 clock buffers, 1 249 clock gates |
| cell area | 1.58 mm² |
| violations after detailed routing | 0 (22 passes) |
| worst setup slack of the nine corners | 117.0 ns (max_ss_100C_1v60), at a 200 ns clock |
| worst hold slack of the nine corners | 0.29 ns (min_ff_n40C_1v95) |

`flow/harden.sh` ended with "rejected", for one reason: "the resolved configuration differs from the written one
in DRT_THREADS". This LibreLane does not write that key into its resolved configuration. The router ran with the
four threads the script asked for, and every other check of the script passed. We also added
`DRT_SAVE_SNAPSHOTS: true` through `EXTRA_CONFIG`, which saves the router's state after each pass and does not
change the result.

### 5.3 Power

`flow/measure.sh` on that layout: the first 5000 test bins of each session in real time, on the routed netlist
with its cell delays, and OpenSTA with the activity of every pin and the extracted wires.

| session | input events in the window | power | of it leakage |
|---|---|---|---|
| indy_20160622_01 | 41 894 | 4.28 µW | 0.64 µW |
| indy_20160630_01 | 26 317 | 3.31 µW | 0.64 µW |
| indy_20170131_02 | 19 626 | 3.38 µW | 0.64 µW |
| **mean** | | **3.66 µW** | |

Real time is met in the three windows: no overrun, and the longest latency is 13.2 µs. The delay annotation has
no errors. The simulations ran without the sandbox of `evaluate/sandbox.py`, which refuses files on the folder
the container mounts.

### 5.4 A chip with a pad ring

The challenge measures the core alone. To see what the decoder would look like as a chip, we put a ring of
SkyWater I/O cells (`sky130_fd_io`) around the routed core and routed every port to a pad of its own.

![The core in a pad ring](docs/masiha_chip_padring_sky130.png)

*The core in its pad ring, 4.9 mm x 4.9 mm. The two rings around the core carry the core supply, and the four
orange bars on the north and south sides connect them to the supply pads.*

| | |
|---|---|
| chip | 4.9 mm x 4.9 mm |
| pads | 144, 36 on each side: 128 signal pads and 16 supply pads |
| pad pitch, centre to centre | 125 µm between signal pads; 122.5 µm or 127.5 µm beside a supply pad, which is 5 µm narrower |
| signal pads | `sky130_ef_io__gpiov2_pad_wrapped`, 60 as inputs and 68 as outputs |
| supply pads | 4 `vccd` and 4 `vssd` (core, 1.8 V) on the north and south sides; 4 `vddio` and 4 `vssio` (pads, 3.3 V) on the west and east sides |
| core supply | two rings, 20 µm wide, joined to the 32 metal-5 straps of the core at both ends |
| routing | 400 nets, 0.41 m of wire, 0 violations in OpenROAD's detailed router |

With 128 ports and a pitch above 120 µm the pads set the size of the chip: the core takes a quarter of it. The
ports keep the order they have on the core's edge, so no two connections have to cross. The core has more pins on its
north and south edges than a side has pads, and 50 connections end on a neighbouring side.

Each pad works in one fixed mode. Its control inputs are tied off: the ones in the 3.3 V domain to the pad's own
tie outputs, the ones in the 1.8 V domain to eight tie cells that sit between the supply rings.

This is a layout study. It has had no design-rule check, no comparison with a schematic, no timing analysis
through the pads and no review of the electrostatic protection. The scripts are in `padring/`.

## 6. Comparison

### 6.1 Against the baseline and our earlier design

| | baseline | earlier design (commit `86ae159`) | this design |
|---|---|---|---|
| hidden layer | 2 x 128 neurons, dense | 2 x 96 neurons, dense | 3 x 96 neurons, 75 % zero |
| test R² | 0.7259 | 0.7375 | 0.7383 |
| power | 5.99 µW, measured by the organisers | about 4.1 µW, estimated from a netlist | 3.66 µW, our run of the flow |
| standard cells in the layout | 260 250 | not laid out | 161 396 |

Per session, against the organisers' measurement of the baseline:

| session | baseline | this design | ratio |
|---|---|---|---|
| indy_20160622_01 | 7.15 µW | 4.28 µW | 0.60 |
| indy_20160630_01 | 5.35 µW | 3.31 µW | 0.62 |
| indy_20170131_02 | 5.47 µW | 3.38 µW | 0.62 |
| **mean** | **5.99 µW** | **3.66 µW** | **0.61** |

The two columns come from different tool versions, so the ratio is an estimate of what the organisers will
measure.

### 6.2 What the sparsity costs

Test R² of pairs of members with the seeds 5 and 12 (3000 steps, unquantised read-out):

| hidden weights | test R² | hidden spikes per bin |
|---|---|---|
| integers, dense | 0.7376 | 9 |
| multiples of 16, dense | 0.7313 | 9 |
| multiples of 16, 50 % zero | 0.7232 | 9 |
| multiples of 16, 75 % zero | 0.7258 | 8 |
| multiples of 16, 87.5 % zero | 0.6941 | 7 |
| multiples of 16, 75 % zero, no bias row | 0.7096 | 10 |

The grid costs 0.006 and the zeros another 0.006, up to three quarters. Beyond that the score falls fast. The
third member buys the loss back: a pool of 16 seeds of the chosen kind gives

| members | mean test R² | best |
|---|---|---|
| 1 | 0.707 | 0.7139 |
| 2 (120 pairs) | 0.7245 | 0.7322 |
| 3 (560 triples) | 0.7309 | 0.7387 (seeds 1, 8, 9: this design) |
| 16 | 0.7387 | |

Two things we tried did not work. Narrower membranes: with 12 bits a pair scores 0.714 and fires twice as often,
with 10 bits 0.664. And holding the grid's largest value as 112 instead of 127 lowers the netlist power by 3 % and
the score to 0.7347.

### 6.3 Estimates against the measurement

Before the layout existed we estimated the power twice, each time as the baseline's measured power times the
ratio of the same estimate for both designs.

| method | estimate |
|---|---|
| synthesised netlist, no wires, ideal clock | 2.8 µW |
| our own layout up to global routing (OpenROAD, 500 bins, no delays) | 3.0 to 3.7 µW |
| the challenge's flow, measured | 3.66 µW |

The netlist estimate read a quarter too low. The fixed flow adds what a netlist does not show: 31 584
timing-repair buffers and 6 044 clock buffers, against 1 268 hold buffers and 692 clock-tree cells in our own
layout. A clock gate per neuron means 288 more gated clocks for clock-tree synthesis to balance.

## 7. Conclusion

Sparse hidden weights and a clock gate per neuron belong together, and together they take 39 % off the baseline's
power at a slightly higher score. Longer training and a wider read-out pay for the accuracy that the sparsity
costs.

The design does not reach two things we wanted. The power stays above 3 µW. Of the 3.66 µW, 0.64 µW is leakage;
in our own trial layout a third of the leakage was in flip-flops, most of them the 23 000 that hold the
per-session bias and read-out weights. The rest is switching: the logic, the gated clocks and the buffers that
the flow adds. And the score stays below 0.75: the 16 members of the pool together reach 0.7387, the same as the
best three, so more members of this kind do not help.

A version with two members (seeds 1 and 9) scores 0.7322 and should draw about a third less. That is below the
0.7359 that an accuracy record needs, so it would be a candidate for the power record only. We have not built it.

## Reproducing

From the root of the challenge repository, after `source env/env.sh`:

    B=<this folder> S=indy_20160630_01
    $B/pipeline/run_pipeline.sh all data/prepared      # three training runs of about five minutes, then the read-out
    tb/run_rtl.sh $B $S data/streams/$S/test_full.hex work/m630
    "$NEAT_PYTHON" tb/score.py $B/submission.json $S data/prepared/$S.npz work/m630/out.txt
    "$NEAT_PYTHON" $B/pipeline/check_bitexact.py $B/models/$S/model.npz data/prepared/$S.npz work/m630/out.txt
    flow/harden.sh $B $S work/hm630 && flow/measure.sh $B $S work/hm630/runs/accepted work/mm630

## Files changed against the baseline

| Path | Change |
|---|---|
| `rtl/neat_decoder.v` | one clock gate per neuron in place of one per member; parameter `WB` (width of the read-out weights), configuration words of two weights each, integrators of WB + 4 + K2 bits |
| `pipeline/snn_train.py` | `--w_step` (grid of the hidden weights) and `--sparsity` (share of zeros); the saved weights are those of the circuit |
| `pipeline/run_pipeline.sh` | seeds 1, 8 and 9, one training run per member, 3000 steps, `--w_step 16 --sparsity 0.75`, `--w_bits 12`, `--lam 0.3` |
| `pipeline/export.py` | joins the members of several runs; `--w_bits`; the fit passes the high-pass |
| `pipeline/snn_m2.py` | `w_bits` in the integer model and in the quantisation; high-pass in the features of the fit |
| `pipeline/gen_rtl.py` | `NEAT_WB`, the new layout of the image |
| `pipeline/check_bitexact.py` | passes `w_bits` to the integer model |

`rtl/neat_neuron.v`, `rtl/neat_clkgate.v` and `pipeline/cells/` are unchanged. `docs/` holds the pictures and
`padring/` the scripts of section 5.4; neither is part of the circuit or the pipeline.

## Licence

Apache-2.0, as the baseline it is built on (`LICENSE`).
