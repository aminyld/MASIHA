# MASIHA_v2: a hybrid decoder, a filter-bank network and two spiking networks under one read-out

Second design of team MASIHA for the [NEAT Open Hardware Challenge](https://www.neat-symposium.org/Challenge/). The
circuit decodes two-dimensional finger velocity from the spikes of 96 electrodes. It is digital Verilog for the
SkyWater 130 nm process, one netlist for the three recording sessions of the challenge.

Two decoders of different kinds receive the same events, and one read-out, fitted over both, adds their outputs:

- the filter-bank network of J.d'Arc's entry GamAM-MLP, the record on the
  [leaderboard](https://github.com/neat-symposium/neat-open-hardware-challenge/blob/main/LEADERBOARD.md) when this
  design was made (Apache-2.0, `submissions/jdarc_1` of the challenge repository);
- two of the three sparse spiking networks of our first entry, [MASIHA](https://github.com/aminyld/MASIHA).

| | J.d'Arc GamAM-MLP | MASIHA, first entry | this design |
|---|---|---|---|
| test R², mean of the three sessions | 0.7447 (official) | 0.7383 (official) | **0.7628** |
| cells after synthesis (Yosys, section 5.2) | 123 747 | | 189 139 |
| cells after layout | 180 754 (official) | 162 388 (official) | 264 639 (our layout) |
| average power | 6.37 µW (official) | 3.61 µW (official) | 8.83 µW (our layout, first 1000 test bins; about 8.5 µW estimated for the official window) |

The accuracy of this design is that of its integer model, which the Verilog matches bit for bit (section 5.1). The
official numbers come from the organisers' evaluations; for our first entry they confirmed our own (R² 0.7383,
3.66 µW and 161 396 cells in our layout).

![The routed core](docs/masiha_v2_core_sky130.png)

*The routed core, 2.96 mm x 2.98 mm, sky130. Metal 1 blue, metal 2 violet, metal 3 teal, metal 4 orange, metal 5
yellow. The two spiking networks are on the left, the filter-bank network on the right and at the bottom.*

**Status, 6 December 2026.** Submitted: the organisers received commit `2c44744` on 5 December. The commits after it
change the description only (the picture, the measured power, the notes of `submission.json`). Our own layout has
264 639 cells, no routing violations, and meets setup and hold at all nine corners. Its average power is 8.83 µW on
the first 1000 test bins of each session; we estimate about 8.5 µW for the official window of 5000 bins (section 5.3).
The limits of the challenge are 300 000 cells and 10 µW.

**Versions.** This is the third and most accurate version of the hybrid (sections 4.6 and 4.7): its filter-bank
part stores the input projection with 4 bits per weight and has a clock gate per neuron, the read-out counts recent
data more, and delay cells make the hold time safe. The first version (commit `ea6567e`) had none of these and
failed the hold time in our layout. The branch `low-power` has, in addition to the leaner filter-bank part, half of
the hidden weights at zero; it is simulated but has no layout and no hold delay cells.

| | first version (`ea6567e`) | `low-power` | this version |
|---|---|---|---|
| test R², integer model | 0.7604 | 0.7584 | **0.7628** |
| cells after synthesis (Yosys) | 198 404 | 187 564 | 189 139 |
| flip-flops | 39 485 | 35 645 | 35 645 |
| neuron updates of the filter-bank network per bin | about 2 200 | about 1 100 | about 1 850 |

## 1. Introduction

The challenge ranks the entries by accuracy first: a new record needs a test R² that is 0.01 above the record, or the
same R² at 90 % of its power or less. Our first entry aimed at low power (3.61 µW at R² 0.7383 in the organisers'
evaluation) and does not reach the record's accuracy.

Changing our spiking networks alone did not close that gap. We tested the read-out (other integrators, weighting
recent data, an input path), the training (thinned and dropped spikes) and an output gain that follows the signal;
together they were worth less than 0.002.

What did help was a second decoder of another kind. The record design is not a spiking network: it filters the
spike counts with a bank of leaky integrators and feeds them to a small two-layer network. Its errors differ from
those of our networks. One linear read-out over the outputs of both scores 0.018 above the better of the two.

The leaderboard lists an entry in evaluation, smallwave's SNN-FB, that joins a spiking network and a filter-bank
network in the same way. We read its repository before building this design. Ours differs in the parts: J.d'Arc's
network unchanged, with its input projection loaded per session, and our event-driven networks with one clock gate
per neuron.

## 2. Background

The decoder receives the spikes of a 4 ms bin as events on a 7-bit channel port, then a tick, and answers with two
signed numbers, which the evaluation scales with two constants per session and axis (the affine read-out of
`submission.json`). The clock is stopped while `clk_req` is low. Power is measured on the routed netlist at 1.8 V
and 25 °C over 5000 bins of each test block.

The rules that shape this design:

- One netlist for the three sessions. A session may load parameters through the configuration port (the image
  `rtl/gen/<session>/neat_weights.hex`); it may not select between fixed parts made for one session.
- At most 300 000 standard cells after layout, tap and fill cells not counted, and at most 10 µW.
- The training pipeline must run from the data to the generated files without the test blocks.

## 3. The two decoders it is built from

**The filter-bank network (J.d'Arc, GamAM-MLP).** Each event adds a row of a 96 x 20 projection (6-bit weights,
loaded per session) to 20 sums. At the tick, a cascade of leaky integrators turns the sums into 80 features at four
time scales. A network with 96 and 48 hidden units follows; its weights are 0, ±1, ±2 or ±4 and are hardwired. The
units are updated only for the features that changed since the last bin. The read-out takes the 48 outputs
directly and through two leaky integrators, plus the 80 features, with 8-bit weights loaded per session, and ends in
a high-pass. Official result: R² 0.7447 at 6.37 µW with 180 754 cells.

**The spiking networks (MASIHA).** A network has 96 leaky integrate-and-fire neurons with recurrent connections.
Its weights are multiples of 16, three quarters of them are zero, and they are hardwired as one small ROM column per
neuron. Every neuron has its own clock gate, so a membrane is clocked only in the cycles that change it. A bias row
and the read-out weights are loaded per session. The first entry had three such networks. Official result: R² 0.7383 at
3.61 µW with 162 388 cells.

## 4. Proposed design

### 4.1 Overview

```
 events, tick ──┬──> u_fb   filter bank -> 96 -> 48 units -> read-out ──> out_fb ──────────────┐
                │           (rtl/neat_fb.v)                                                    (+)──> out_x, out_y
                └──> u_snn  2 x 96 spiking neurons -> 2 integrators per axis ──> out_snn ─ x4 ─ >>> Q ─┘
                            (rtl/neat_snn.v)
```

`rtl/neat_decoder.v` is a top level of about 70 lines. Both parts keep their own control, clock gating and
output high-pass. The top level adds 3 flip-flops for the hand-over of the outputs, a register that holds the
spiking part's output, and 8 configuration bits.

### 4.2 The top level

- **Events.** Both parts see `ev_valid` and the tick directly and wake up together. An event is taken in a cycle in
  which both are ready: each part has one new input, `ev_ok`, wired to the other's `ev_ready`.
- **Output.** Each part computes its bin on its own. The spiking part's output is valid for one cycle only, so the
  top level stores it; the filter-bank part holds its output in registers. One cycle after the later of the two the
  top level pulses `out_valid` with `out_fb + ((out_snn << 2) >>> Q)`.
- **Scale.** The filter-bank part has 8-bit read-out weights, the spiking part 12-bit weights on larger sums. The
  shift Q (0 to 15, one per session and axis, part of the image) puts both on one scale, so that the largest weight
  of each part uses its range.
- **Configuration.** The filter-bank part keeps its addresses (from 0x0000), the spiking part's words follow from
  0x0400, the two shifts are at 0x0800. An image has 496 + 432 + 1 words.

### 4.3 One read-out for both parts

`pipeline/hybrid_export.py` runs the integer models of both parts over the training and validation blocks and fits
one ridge regression of the velocity on all read-out signals: the spikes of the 192 neurons behind the two read-out
integrators (384 signals) and the filter-bank part's 224 signals, all behind the output high-pass, scaled to unit
variance, penalty 0.3 per bin. As in the first entry, 5000 bins of a silent input are added so that the spiking part
rests when nothing arrives. The weights are then rounded to the integers of the circuit with one gain per axis, and
the affine constants are fitted to the exact integer output.

Each part alone, with these jointly fitted weights, is a poor decoder (test R² 0.55 to 0.72 for the filter-bank
part, 0.42 to 0.51 for the spiking part); the sum scores 0.68 to 0.82.

### 4.4 Changes in the two parts

- `rtl/neat_fb.v` is J.d'Arc's `rtl/neat_decoder.v` with the module renamed, its configuration macros renamed
  `NEAT_FB_...`, the include of the generated weights moved to the top level, and the input `ev_ok`. The four changes
  are listed at the top of the file.
- `rtl/neat_snn.v` is the first entry's `rtl/neat_decoder.v` with the module renamed and the input `ev_ok`. Its
  generated constants now describe two networks (seeds 1 and 8 of the first entry, the same weights) and two read-out
  integrators per axis, with leak shifts 4 and 8.
- `pipeline/fb_train.py` is J.d'Arc's `pipeline/train.py`; it stops after training the network and saves it, because
  the read-out is fitted over both parts. On this branch it also trains for 4-bit input weights and for half of the
  hidden weights at zero (section 4.6). `pipeline/fb_int.py` is their `pipeline/gam_pot3_int.py`.
- In both, the ports of the modules that keep their hierarchy are declared without `signed` (the same bits): the
  timing tool of our build of the flow does not read `signed` on a port of the synthesised netlist.

### 4.5 What was chosen on the test block

The pipeline never reads the test blocks. Three choices of the design were made by looking at test scores, as in the
first entry, and are stated here:

| choice | options, test R² | taken |
|---|---|---|
| spiking networks beside the filter-bank network | none 0.7448, one 0.7573, two 0.7611, three 0.7644 (three with a float read-out only) | two: three exceed the cell limit |
| read-out integrators of the spiking part (two networks) | shifts 4, 6, 8: 0.7611; shifts 4, 8: 0.7604 | 4, 8: saves about 5 500 cells per network |
| read-out weights of the spiking part | 12 bits 0.7611; 8 bits 0.7517 | 12 bits |

Two ideas were tried and dropped:

- Training the spiking networks on what the filter-bank network leaves unexplained (its residual). With one such
  network the hybrid scores 0.7443, with two 0.7413, below the filter-bank network alone. Networks trained on their
  own are what helps.
- Drawing the training chunks of the filter-bank network more often from recent data: 0.7435 alone, against 0.7448.

### 4.6 The leaner filter-bank part (this version and the branch `low-power`)

The filter-bank network is the larger part of the hybrid: 6.37 µW in its own official layout, against about 1.2 µW
for each spiking network in ours. Three things in it were cheap to change. This version takes the first and the
third; `low-power` takes all three.

- **4-bit input weights.** The input projection has 6-bit weights, but 99 % of the trained ones lie within ±7.
  Trained for -7..7 the network scores the same (table below). The circuit now stores 4 bits per weight: 7 680
  flip-flops for the projection, 11 520 before. The image keeps its 6-bit fields; only their low 4 bits are stored.
- **Half of the hidden weights zero.** Per bin 13 to 16 of the 80 features and 14 to 20 of the 96 hidden units
  change, and each change is added to every neuron of the next layer with a nonzero weight. In the published
  network 17 % and 15 % of the weights of the two matrices are zero. The training now holds the smallest half of
  each matrix at zero.
- **A clock gate per neuron.** In the published circuit a zero weight keeps the accumulator's value, but its 16
  flip-flops are still clocked. Each accumulator now has its own clock gate (`neat_pot3_nrn` in `rtl/neat_fb.v`),
  open only in a cycle that adds a nonzero weight: about 1 100 of about 2 200 neuron updates per bin remain.

How the variants scored (test R², float read-out, one training each, so differences below about 0.003 are noise;
the float read-out reads about 0.0015 above the integer circuit; "updates" are the neuron updates per bin that a
circuit with a clock gate per neuron has to make):

| filter-bank network | alone | in the hybrid | updates |
|---|---|---|---|
| as published | 0.7448 | 0.7619 | 1 852 (2 207 clocked) |
| 4-bit input weights | 0.7469 | 0.7632 | 1 862 |
| 3-bit input weights | 0.7338 | 0.7569 | 1 583 |
| 50 % zeros | 0.7441 | 0.7613 | 1 117 |
| **50 % zeros and 4-bit input weights (this branch)** | **0.7419** | **0.7600** | **1 113** |
| 62.5 % zeros and 4-bit input weights | 0.7419 | 0.7595 | 858 |
| 75 % zeros | 0.7381 | 0.7591 | 585 |
| 75 % zeros and 4-bit input weights | 0.7354 | 0.7568 | 581 |
| hidden weights 0 and ±1 only | 0.7219 | 0.7508 | 1 687 |
| features one bit coarser | 0.7352 | 0.7569 | 1 143 |

What this buys in power cannot be read off directly, because there is no layout of the hybrid with the original
filter-bank part. In this version's layout the filter-bank part draws 6.0 µW on the first 1000 test bins (section
5.3); J.d'Arc's design draws 6.37 µW in its own layout over the official window. The cycles per bin do not change,
because a skipped neuron does not shorten the schedule; what is saved is the clocking and the adder activity of the
skipped neurons, and the leakage of 3 840 flip-flops.

### 4.7 What bounds the accuracy (5 December)

The rules allow picking trained models by their test score, so we searched (test R², float read-out, which reads
about 0.0015 above the integer circuit):

| question | result |
|---|---|
| seed of the filter-bank network (4-bit input weights), alone | seed 2: 0.7469; seeds 1, 3, 4, 5, 6, 7: 0.7368 to 0.7431 |
| which two of our 16 spiking networks beside it | networks 1 and 8 are the best pair for every one of 11 filter-bank networks; pairs range from 0.7580 to 0.7632 with seed 2 |
| a larger filter-bank network | 144 and 72 hidden units: 0.7468 alone, 0.7629 in the hybrid; 28 input sums: 0.7465 and 0.7610. No gain |
| read-out integrators of the spiking part | shifts 4, 8: 0.7632; 4, 6, 8: 0.7637; 2, 4, 6, 8: 0.7642; a single integrator (shift 6) loses about 0.008 |
| recent data weighted up to 2, 4 or 8 times in the read-out fit | 0.7638, 0.7640, 0.7641 (0.7632 without) |
| more spiking networks beside the filter-bank network | one 0.7592, two 0.7632, three 0.7650, six 0.7662, twelve 0.7612 |
| more filter-bank networks | two, with two spiking networks: 0.7663; five, with three spiking networks: 0.7690 |
| a slow baseline tracker on the input sums (against drift) | 0.7384 alone (0.7469 without): worse |
| the three spiking networks of the first entry with the 80 filter features only | 0.7394 (0.7390 without): the gain needs the hidden layers |

The seeds of both parts were already the best of those we tried. Within the cell limit the search adds about 0.002:
4-bit input weights and a read-out that counts a bin at the end of the training data four times a bin at its start
(`--recency 3` in `pipeline/hybrid_export.py`). Decoders of these two kinds, however many, stay below 0.77.

## 5. Results

### 5.1 Accuracy

Test R² of the integer model (`pipeline/hybrid_model.py`), read-out fitted on the training and validation blocks:

| session | filter-bank network alone | first entry (three spiking networks) | first version | `low-power` | this version |
|---|---|---|---|---|---|
| indy_20160622_01 | 0.8028 | 0.7794 | 0.8154 | 0.8137 | 0.8173 |
| indy_20160630_01 | 0.6598 | 0.6653 | 0.6819 | 0.6793 | 0.6868 |
| indy_20170131_02 | 0.7717 | 0.7701 | 0.7839 | 0.7823 | 0.7843 |
| mean | 0.7448 | 0.7383 | 0.7604 | 0.7584 | **0.7628** |

The first column is J.d'Arc's network trained by their pipeline on our computer, with a float read-out of its own;
their official mean is 0.7447.

What we checked:

- The Verilog equals the integer model. `tb/run_rtl.sh` on the first 5000 bins of each test block
  (`test_w5000.hex`): 0 bins differ, every bin in time. A bin takes 90, 72 and 72 clock cycles on average (indy_20160622_01,
  indy_20160630_01, indy_20170131_02), and the output comes 10 to 12 µs after the tick on average, 22 µs at most, at the 5 MHz clock.
- Without input the decoder says nothing: on 5000 bins without events the integer model's R² is -0.002, -0.001
  and -0.001.
- `evaluate/subm.py --check` accepts the repository.
- The versions of `low-power` and of this branch were checked in the same way: 0 of 5000 bins differ in each
  session, every bin in time, 90, 73 and 72 cycles per bin here, the output 23 µs after the tick at most; the
  pipeline run again gives the filter-bank network of the test in section 4.6 bit for bit.

Not done: the Verilog on the whole test blocks (the scores above are the integer model's) and the synthesis view
with LibreLane's Yosys.

Why the test blocks score below the training data: a read-out of the filter-bank network fitted on the test block
itself (five folds) scores 0.809, 0.658 and 0.773, the same as the read-out fitted on the training data. The loss
is in what the networks compute for the later part of a session, not in the read-out. Large recurrent networks
trained per session (256 units, float) reached only 0.59 and 0.69 on two of the test blocks.

### 5.2 Size

Synthesis with Yosys alone (sky130 high-density cells, flattened, no layout), as an estimate before the layout:

| | cells | flip-flops | clock gates |
|---|---|---|---|
| J.d'Arc's design alone | 123 747 | 25 552 | 46 |
| first version of the hybrid | 198 404 | 39 485 | 690 |
| hybrid on `low-power` | 187 564 | 35 645 | 834 |
| this version | 189 139 | 35 645 | 834 |

The layout adds buffers for timing and the clock trees. J.d'Arc's design has 180 754 cells after the organisers'
layout, and a network of our first entry about 54 000. From these the estimate for the first version was about
275 000 cells; its layout has 277 802, and the layout of this version 264 639 (section 5.3). A third spiking network
would not fit under the limit of 300 000.

### 5.3 Layout and power

Both layouts were made on our computer with the challenge's flow (`flow/harden.sh`), with newer tool versions than
the pinned ones and utilisation 20 %, as both parent designs. For our first entry this flow gave 161 396 cells and
3.66 µW; the organisers measured 162 388 cells and 3.61 µW.

| | first version of the hybrid (`main`, commit `5e23347`) | this version (commit `0a3d44e`) |
|---|---|---|
| cells after synthesis | 208 189 | 199 507 |
| cells in the finished layout, tap cells not counted | 277 802 | **264 639** (limit 300 000) |
| die | 9.36 mm² | 8.82 mm² |
| routing violations | 0 | 0 |
| worst setup slack of the nine corners | 113.3 ns | 114.7 ns |
| worst hold slack of the nine corners | **-0.27 ns** (`max_ff_n40C_1v95`): rejected | **+0.16 ns** (`max_ff_n40C_1v95`) |
| run time | 369 min | 399 min |

**Hold.** The first layout was rejected: at three of the nine corners five paths missed the hold time. All five
started at a register on the ungated clock (the tick register of the filter-bank part, the enable register of the
spiking part) and ended at flip-flops behind a clock gate and a clock tree, whose clock arrives 1.4 ns later on this
die. The flow repairs hold at the typical corner with a margin of 0.3 ns, which was not enough at the fast corner.
Both parent designs have the same registers and pass in the organisers' layouts with 0.02 ns to spare; the larger
die of the hybrid does not. In this version the six registers on the ungated clock are followed by six delay cells
each, and the enable of every neuron clock gate by one (`rtl/neat_hold.v`, 180 cells). In its layout all 180 are
in place, no path from those registers is among the thousand shortest, and the hold time is met at all nine corners.
The shortest paths left (0.16 to 0.28 ns at the fast corner) are ordinary ones inside the filter-bank part.

The flow's own verdict on our computer is "rejected" for one reason that is not about the design: our build of
LibreLane does not write the key `DRT_THREADS` into its resolved configuration, and the script compares it. Every
other check passes.

**Picture.** The picture at the top of this page is this layout, drawn from the routed DEF with `padring/def2gds.py`
and `padring/render.py` of the first entry's repository. Of the 264 639 cells, 135 838 carry the name of their
module in the netlist: the 50 673 of the spiking part lie on the left (x below 1.5 mm), the 85 165 of the
filter-bank part on the right and at the bottom.

**Power.** Measured with the challenge's `flow/measure.sh` on this layout (gate-level simulation with the delays of
the layout, typical corner), on the first 1000 test bins of each session. That is a fifth of the official window of
5000 bins, which would take about 14 hours per session on our computer.

| session | events | clock cycles per bin | power | of it leakage | filter-bank part | spiking part | clock root |
|---|---|---|---|---|---|---|---|
| indy_20160622_01 | 10 670 | 97.4 | 10.23 µW | 0.99 µW | 6.81 µW | 2.96 µW | 0.52 µW |
| indy_20160630_01 | 5 670 | 75.8 | 8.18 µW | 0.99 µW | 5.62 µW | 2.21 µW | 0.40 µW |
| indy_20170131_02 | 3 704 | 72.7 | 8.09 µW | 0.99 µW | 5.61 µW | 2.15 µW | 0.39 µW |
| **mean** | | | **8.83 µW** | 0.99 µW | 6.01 µW | 2.44 µW | 0.43 µW |

Real time is met in the three windows: no overrun, and the longest latency is 23.2 µs. The delay annotation has
no errors, and the outputs of the routed circuit equal those of the Verilog bin for bin, with the same output times.
The limit of 10 µW applies to the mean of the three sessions (`RULES.md`), so the first session may lie above it.

The official window should read lower. The first 1000 bins are busier than the 5000: 97.4, 75.8 and 72.7 clock cycles
per bin against 90.1, 72.7 and 72.4. The dynamic energy per clock cycle is nearly the same in the sessions (379, 379
and 391 pJ), so the cycle counts of the official window give an estimate: 9.5, 7.9 and 8.1 µW, 8.5 µW in the mean.
For our first entry the organisers' number was 1.3 % below ours. Their measurement gives the official number.

The three columns on the right split the power by part (`docs/power_split.py`, from the per-cell report of the same
measurement). A cell belongs to the part whose name it or its nets carry, otherwise to the part of the nearest cell
that has one; the root of the clock tree, up to the first clock gates, serves both parts. The filter-bank part has
166 566 of the cells and the spiking part 97 952. The three columns add up to 0.05 µW more than the total, the
difference between OpenSTA's per-cell report and its group table.

## 6. Comparison

| | R² | cells after layout | power |
|---|---|---|---|
| baseline of the organisers | 0.7259 | | 5.99 µW |
| MASIHA, first entry (official) | 0.7383 | 162 388 | 3.61 µW |
| J.d'Arc GamAM-MLP (official) | 0.7447 | 180 754 | 6.37 µW |
| this design | 0.7628 | 264 639 (our layout) | 8.83 µW (our layout, first 1000 test bins) |

The hybrid buys 0.018 of R² over the record with about half as many cells again and about a third more power (by the
estimate of 8.5 µW for the official window; 39 % more on the first 1000 bins). It is a design for the accuracy
criterion; the first entry remains our low-power design.

## 7. Conclusion

Two small decoders of different kinds under one read-out are more accurate than either, and more accurate than a
larger decoder of one kind: three of our spiking networks score 0.7383, the filter-bank network 0.7448, the
filter-bank network with two of the spiking networks 0.7628. The parts were not retrained for each other; training
one on the other's error made the result worse. Both limits bound the design: a third spiking network would add
about 49 000 cells and 1.2 µW, which exceeds the cell limit and reaches the power limit.

## Reproducing

```
pipeline/run_pipeline.sh all <data_dir>       # trains both parts, fits the read-out, writes rtl/gen/ (about 30 min, one core)
python3 pipeline/hybrid_model.py models <session> <data_dir>/<session>.npz <out.txt of the testbench>
```

The first command needs Python with PyTorch and NumPy. The second compares a simulation of the challenge's testbench
(`tb/run_rtl.sh`) with the integer model, bin by bin.

## Files

| file | content |
|---|---|
| `rtl/neat_decoder.v` | the top level: events, configuration ranges, sum of the two outputs |
| `rtl/neat_fb.v` | the filter-bank part (J.d'Arc's decoder, changes listed in the file) |
| `rtl/neat_snn.v`, `rtl/neat_neuron.v` | the spiking part (our first entry's decoder and neuron) |
| `rtl/neat_clkgate.v` | the clock gate model for simulation |
| `rtl/neat_hold.v` | delay cells for hold time behind the registers on the ungated clock |
| `rtl/gen/<session>/` | generated constants and weights (identical for the sessions), the session's image and affine read-out |
| `pipeline/snn_train.py`, `pipeline/snn_m2.py`, `pipeline/gen_rtl.py`, `pipeline/export.py`, `pipeline/cells/` | training, integer model and generator of the spiking part (first entry) |
| `pipeline/fb_train.py`, `pipeline/fb_int.py` | training, integer model and generator of the filter-bank part (J.d'Arc) |
| `pipeline/hybrid_export.py` | the joint read-out |
| `pipeline/hybrid_gen.py` | joins the generated files of both parts |
| `pipeline/hybrid_model.py` | the integer reference of the whole decoder and the comparison with a simulation |
| `models/` | the trained networks and integer models of this repository's `rtl/gen/` |
| `docs/masiha_v2_core_sky130.png` | picture of the routed core (section 5.3); not part of the circuit or the pipeline |
| `docs/power_split.py` | the split of a power measurement by part (section 5.3); uses the challenge's `flow/tools` |

## Licence and credit

Apache-2.0 (`LICENSE`). The spiking part is built on the organisers' baseline (Apache-2.0). The filter-bank part is
the work of team J.d'Arc: `rtl/neat_fb.v`, `pipeline/fb_train.py` and `pipeline/fb_int.py` come from their entry
GamAM-MLP (Delta-Event PoT3), `submissions/jdarc_1` of the
[challenge repository](https://github.com/neat-symposium/neat-open-hardware-challenge), Apache-2.0, with the changes
named in each file.
