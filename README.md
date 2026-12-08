# MASIHA: a hybrid decoder, a filter-bank network and two spiking networks under one read-out

Design of team MASIHA for the [NEAT Open Hardware Challenge](https://www.neat-symposium.org/Challenge/). The
circuit decodes two-dimensional finger velocity from the spikes of 96 electrodes. It is digital Verilog for the
SkyWater 130 nm process, one netlist for the three recording sessions of the challenge.

Two decoders of different kinds receive the same events, and one read-out, fitted over both, adds their outputs:

- a filter-bank network: the network and the training of J.d'Arc's entry GamAM-MLP, with one input matrix per
  session;
- two of the three sparse spiking networks of our first entry, [MASIHA](https://github.com/aminyld/MASIHA).

This is the fourth version of the hybrid. The second is our second entry (commit `2c44744`, section "Versions"). The third and
the fourth keep its two networks and its score and aim at less power. In the third, the filter-bank network runs on
the filter-bank circuit of smallwave's entry SNN-FB, with the neuron adder of Akshobhya's entry "SNN-FB, lower
power" and with our own input stage, which loads the input matrix per session. The fourth adds a dead-band: a
feature of the two fast filter stages is sent to the network only when it has moved two steps. That removes two
thirds of the first layer's updates and costs 0.0001 of R².

| | smallwave SNN-FB | Akshobhya SNN-FB, lower power | our second entry | this version |
|---|---|---|---|---|
| test R², mean of the three sessions | 0.7614 (official) | 0.7614 (official) | 0.7628 (official) | **0.7625** (official) |
| cells after synthesis (Yosys, section 5.2) | 211 401 | | 189 139 | 162 027 |
| cells after layout | 280 978 (official) | 271 693 (official) | 265 819 (official) | 243 892 (official; 239 692 in our layout) |
| average power | 8.69 µW (official) | 7.56 µW (official) | 8.63 µW (official) | **5.20 µW** (official, the power record; in our layout 5.38 µW on the first 1000 test bins and 5.2 µW estimated for the official window, section 5.3) |

**This repository** holds every design of the team. `main` is the newest, the fourth version of the hybrid. The
others are kept as they were:

| design | where | state |
|---|---|---|
| first entry: three sparse spiking networks | branch `entry-1` (commit `c5b35c0`; `v1` is the same commit) | evaluated by the organisers: R² 0.7383, 3.61 µW, 162 388 cells, eligible, no record |
| second entry: the hybrid on J.d'Arc's filter-bank circuit | branch `entry-2` (commit `2c44744`); branch `v2` is the same circuit with the picture and the measured power | submitted from the repository [MASIHA_v2](https://github.com/aminyld/MASIHA_v2), where that commit stays; evaluated by the organisers: R² 0.7628, 8.63 µW, 265 819 cells, eligible, no record |
| the second entry with half of the hidden weights zero | branch `v2-low-power` | not submitted |
| third version: the filter-bank network on smallwave's circuit | branch `v3` | not submitted; superseded by the fourth |
| fourth version: the third with a dead-band on the fast features | `main` | third entry (commit `0829bdd`), evaluated by the organisers: R² 0.7625, 5.20 µW, 243 892 cells, eligible, the power record since 8 December; this description |

The accuracy of our versions is that of their integer models, which the Verilog matches bit for bit (section 5.1).
"Official" marks the organisers' evaluations, published on 7 and 8 December.

![The routed core of this version](docs/masiha_entry3_core_sky130.png)

*The routed core of this version (the third entry, commit `0829bdd`) in our layout, 2.82 mm x 2.83 mm, sky130.
Metal 1 blue, metal 2 violet, metal 3 teal, metal 4 orange, metal 5 yellow. The two spiking networks are on the
right. The filter-bank part fills the left and the bottom: its filter channels at the lower left, its two layers at
the bottom and in the middle, and at the upper left the store of the input matrix, which has the most wiring on the
upper layers.*

**Status, 8 December 2026.** This version is the team's third entry, commit `0829bdd`. The organisers evaluated it
and it holds the power record of the challenge: R² 0.7625 at 5.20 µW (5.96, 4.77 and 4.86 µW in the three
sessions), 243 892 cells on a die of 7.88 mm² at 20 % utilisation
([their report](https://github.com/neat-symposium/neat-open-hardware-challenge/blob/main/submissions/masiha_3/EVALUATION.md)).
The record before it was Akshobhya's "SNN-FB, lower power", 0.7614 at 7.56 µW. Our own layout of the entry has
239 692 cells and draws 5.38 µW on the first 1000 test bins; our estimate for the official window was 5.2 µW
(section 5.3). Our second entry (commit `2c44744`, branch `entry-2`) was evaluated at R² 0.7628 and 8.63 µW:
eligible, no record. After the evaluation `main` got two corrections that the organisers asked for, with no change
to the circuit: the header of `rtl/neat_decoder.v` names the sources of the filter-bank part as the header of
`rtl/neat_fb.v` does, and section 4.5 says where the pipeline reads the test blocks.

**Versions.**

| | first version of the hybrid (`ea6567e`) | second entry (`2c44744`) | `v2-low-power` | third version (`v3`) | this version |
|---|---|---|---|---|---|
| filter-bank circuit | J.d'Arc's | J.d'Arc's, 4-bit input store, a clock gate per neuron | the same, half of the hidden weights zero | smallwave's, our input store, Akshobhya's adder | the same, with a dead-band on the fast features |
| test R², integer model | 0.7604 | 0.7628 | 0.7584 | 0.7626 | **0.7625** |
| cells after synthesis (Yosys) | 198 404 | 189 139 | 187 564 | 161 159 | 162 027 |
| flip-flops | 39 485 | 35 645 | 35 645 | 30 899 | 30 948 |
| clock cycles per bin (indy_20160622_01 / indy_20160630_01, first 5000 test bins) | 90 / 72 | 90 / 73 | 90 / 73 | 74 / 60 | 62 / 48 |
| our layout | hold time failed | 264 639 cells, 8.83 µW on the first 1000 test bins | none | stopped for the fourth version | 239 692 cells, 5.38 µW on the first 1000 test bins |

## 1. Introduction

A record of the challenge needs a test R² that is 0.01 above the record, or at least the record's R² at 90 % of its
power or less. Our first entry aimed at low power (3.61 µW at R² 0.7383 in the organisers' evaluation). Our second
aimed at accuracy: a filter-bank network beside two of our spiking networks under one read-out scores 0.7628, at
about 8.5 µW.

While it waited in the queue, two entries with the same kind of hybrid were listed ahead of it and after it:
smallwave's SNN-FB (0.7614 by their README) and Akshobhya's rebuild of SNN-FB for lower power (the same outputs at
7.56 µW by their measurement). If they are accepted, the accuracy bar moves to about 0.771, which no mix of these
two kinds of decoder reaches within the limits of the challenge (section 4.6). What remains open is power at that
accuracy.

Comparing the three hybrids showed where each spends its power. In ours, the filter-bank part draws 5.6 to 6.8 µW
and the two spiking networks 2.2 to 3.0 µW (section 5.3). In SNN-FB the spiking part is the larger one: smallwave
report 4.56 µW for their entry SNN-3x80, whose three spiking networks are the spiking part of SNN-FB, and Akshobhya
measure 8.69 µW for the whole SNN-FB. Their
filter-bank circuit is leaner than J.d'Arc's, which ours used; our spiking networks, sparse and with one clock gate
per neuron, are leaner than theirs. This version puts the two lean halves together.

It could not be done by taking their trained network as well: with our two spiking networks it scores 0.759. Their
network has one input matrix for the three sessions, ours one per session, and ours is the more accurate (0.7469
alone against 0.7375). But the two filter-bank circuits compute almost the same arithmetic, so our trained network
runs on their circuit once the circuit loads the input matrix per session (section 3).

The fourth version came from counting what this circuit does in a bin. Most of its cycles update the first hidden
layer, one cycle for every feature that changed, and most of these changes are single steps of the two fast filter
stages. With a dead-band of two steps on these 40 features the layer is updated for 4 to 6 features per bin
instead of 13 to 16, and the score stays (section 4.2).

## 2. Background

The decoder receives the spikes of a 4 ms bin as events on a 7-bit channel port, then a tick, and answers with two
signed numbers, which the evaluation scales with two constants per session and axis (the affine read-out of
`submission.json`). The clock is stopped while `clk_req` is low. Power is measured on the routed netlist at 1.8 V
and 25 °C over the first 5000 bins of each test block.

The rules that shape this design:

- One netlist for the three sessions. A session may load parameters through the configuration port (the image
  `rtl/gen/<session>/neat_weights.hex`); it may not select between fixed parts made for one session.
- At most 300 000 standard cells after layout, tap and fill cells not counted, and at most 10 µW.
- The training pipeline must run from the data to the generated files without the test blocks.
- An entry may build on published entries, if it says what it took and what it changed.

## 3. What it is built from

**The filter-bank network (J.d'Arc, GamAM-MLP).** Each event adds a row of a 96 x 20 input matrix, loaded per
session, to 20 sums. At the tick, a cascade of leaky integrators turns the sums into 80 features at four time
scales. A network with 96 and 48 hidden units follows; its weights are 0, ±1, ±2 or ±4 and are hardwired. The units
are updated only for the inputs that changed since the last bin. `pipeline/fb_train.py` is J.d'Arc's training,
unchanged since our second entry: 4-bit input weights, seed 2 (section 4.5).

**The filter-bank circuit (smallwave, SNN-FB).** `rtl/hyb_fb.v` of their entry computes a network of the same shape
with the same filter constants. It runs the whole filter cascade in one cycle per bin. One pending mask then serves
the three stages in turn: every changed feature, every changed unit of the first hidden layer and every changed
unit of the second takes one cycle, in which a registered one-hot row code selects the weights and the change is
broadcast as sign and magnitude. A bin costs 6 cycles and one per change, 38 to 45 on the test data; J.d'Arc's
circuit needs 72 to 90 cycles per bin in its official evaluation. Its read-out multiplies the changes of the second hidden layer
with 8-bit weights for three taps: direct, and behind leaky integrators with shifts 3 and 5.

**The neuron adder (Akshobhya, SNN-FB, lower power).** The adder of a filter-bank neuron as a netlist of 118 cells,
found by a search over synthesis scripts and proved equal to the code (their `pipeline/cells/`).

**The spiking networks (MASIHA).** A network has 96 leaky integrate-and-fire neurons with recurrent connections.
Its weights are multiples of 16, three quarters of them are zero, and they are hardwired as one small ROM column per
neuron. Every neuron has its own clock gate, so a membrane is clocked only in the cycles that change it. A bias row
and the read-out weights are loaded per session.

**The two filter-bank circuits agree.** J.d'Arc's integer model and smallwave's have the same leak shifts (3, 4, 5,
6 and 8), the same feature scales and the same layer arithmetic; they differ in how the filters round. On our
trained network, over the first 60 000 bins of each session, 0.4 % of the features differ, by 1, and 0.5 to 1.5 % of
the outputs of the second hidden layer, by 3 at most. The network is therefore not trained again. The read-out is
fitted to the exact outputs of the new circuit.

## 4. Proposed design

### 4.1 Overview

```
 events, tick ──┬──> u_fb   filter bank -> 96 -> 48 units -> read-out ──> out_fb ──────────────┐
                │           (rtl/neat_fb.v)                                                    (+)──> out_x, out_y
                └──> u_snn  2 x 96 spiking neurons -> 2 integrators per axis ──> out_snn ─ x4 ─ >>> Q ─┘
                            (rtl/neat_snn.v)
```

`rtl/neat_decoder.v`, the top level, and `rtl/neat_snn.v`, the spiking part, are those of the second entry.
`rtl/neat_fb.v` is new.

### 4.2 The filter-bank part

Taken from smallwave's `rtl/hyb_fb.v`, unchanged but for the names: the filter channel, the neuron, the pending mask
and the change-only updates of the two layers, the one-hot row codes, the read-out products and its two leaky
integrators. Taken from Akshobhya's `rtl/hyb_fb.v`: the adder of the neuron as a netlist.

Ours:

- **The input matrix per session.** 96 rows of 20 weights with 4 bits each, in 7 680 flip-flops with an enable, on
  one clock that runs only while the image is loaded. The image carries a row in three words: the first two wait in
  a shift register, and the row is written when the third is on the port. An event's channel is registered and
  selects the stored row through a multiplexer, as in our second entry. In SNN-FB the input matrix is fixed logic,
  the same for the three sessions. (The first form of this store had one clock gate per configuration word and a
  one-hot read-out of the rows. It computed the same, but the global router needed hours there, section 5.3.)
- **A decoder part of its own.** The module has the interface of `rtl/neat_snn.v`: its own configuration words, its
  own core clock gate and clock request, the input `ev_ok` (an event is taken only when the other part takes it
  too), a latch for a tick that arrives while its clock is stopped, and delay cells behind the two registers on the
  ungated clock (`rtl/neat_hold.v`), which made the hold time safe in the layout of the second entry.
- **The output.** The read-out has its own high-pass, and its output is registered, because the top level reads it
  when both parts are done.
- **A dead-band on the fast features.** In SNN-FB every feature that changed is sent to the first hidden layer, one
  cycle each, and in each of these cycles the 96 accumulators of the layer are clocked. On our network 13 to 16 of
  the 80 features change per test bin, nearly nine tenths of them in the two stages with the shortest memory (leak
  shifts 3 and 4), mostly by one step. Here a feature of these two stages is sent only when it differs by two steps
  or more from the value the layer holds, and only then is that value replaced. The features of the two slow stages
  are sent at every change, as before. The layer then receives 4.2 to 6.0 features per test bin, the filter-bank
  part needs 27 to 33 cycles per bin instead of 38 to 45, and the test R² is 0.7625 instead of 0.7626 (section 4.5).
  The integer model has the same rule (`sent` in `pipeline/fbs_int.py`), and the read-out is fitted to the outputs
  with it.

The hidden weights are generated as ROM columns in smallwave's style by `pipeline/hybrid_gen.py`. An image has 288
words for the input matrix, 72 for the read-out of the filter-bank part, 432 for the spiking part and one for the
two output shifts.

### 4.3 The top level

- **Events.** Both parts see `ev_valid` and the tick directly and wake up together. An event is taken in a cycle in
  which both are ready.
- **Output.** Each part computes its bin on its own. The top level stores the spiking part's output, waits for the
  later of the two, and pulses `out_valid` with `out_fb + ((out_snn << 2) >>> Q)`.
- **Scale.** The filter-bank part has 8-bit read-out weights, the spiking part 12-bit weights on larger sums. The
  shift Q (0 to 15, one per session and axis, part of the image) puts both on one scale.
- **Configuration.** The filter-bank part's words start at 0x0000, the spiking part's at 0x0400, the two shifts are
  at 0x0800.

### 4.4 One read-out for both parts

`pipeline/hybrid_export.py` runs the integer models of both parts over the training and validation blocks and fits
one ridge regression of the velocity on all read-out signals: the spikes of the 192 neurons behind the two read-out
integrators (384 signals) and the 48 outputs of the filter-bank network at its three taps (144 signals), all behind
the output high-pass and scaled to unit variance. A bin at the end of the data counts four times a bin at its
start. 5000 bins of a silent input are added so that the spiking part rests when nothing arrives. The weights are
then rounded to the integers of the circuit, with one gain per axis and one output shift per tap of the filter-bank
part, and the affine constants are fitted to the exact integer output.

Each part alone, with these jointly fitted weights, is a poor decoder (test R² 0.50 to 0.71 for the filter-bank
part, 0.42 to 0.55 for the spiking part); the sum scores 0.69 to 0.82.

### 4.5 What was chosen on the test block

The training and the fit of the read-out use the training and validation blocks only. The pipeline reads a test
block in one place: at the end of `pipeline/hybrid_export.py`, when the block holds data, it runs the integer model
over it to print the score and to record the value ranges in `models/hybrid.json`. The generated files are the same
without it; the organisers' retraining on data without the test block gave the same files, bit for bit. An earlier
version of this section said that the pipeline never reads the test blocks, which was wrong in that one place.

The rules allow choosing settings and trained models by their test score;
these choices were made that way (test R², mean of the three sessions):

| choice | options | taken |
|---|---|---|
| seed of the filter-bank network, alone | seed 2: 0.7469; seeds 1, 3, 4, 5, 6, 7: 0.7368 to 0.7431 | seed 2 |
| which two of our 16 spiking networks | networks 1 and 8 are the best pair for every filter-bank network we tried; with smallwave's own network the 120 pairs range from 0.7435 to 0.7591 | 1 and 8 |
| read-out integrators of the spiking part | shifts 4, 8: 0.7621; shifts 4, 6, 8: 0.7624 | 4, 8: saves about 5 500 cells per network |
| ridge penalty per bin | 0.03: 0.7615; 0.05: 0.7619; 0.1: 0.7626; 0.3: 0.7621; 1.0: 0.7603 | 0.1 |
| weight of the last bin of the data against the first | 1: 0.7613; 2: 0.7616; 3: 0.7620; 4: 0.7621; 6: 0.7621; 9: 0.7622 (penalty 0.3) | 4 (`--recency 3`) |
| dead-band: the smallest change that is sent on | none: 0.7626; 2 on the features of stage 1: 0.7623; 2 on those of stage 2: 0.7625; 2 on both: 0.7625; 3 on stage 1: 0.7604; 2 on all 80 features: 0.7606; 2 on the outputs of the first layer: 0.7591 | 2 on the features of stages 1 and 2 |

The rows above the last were measured without the dead-band.

The filter-bank network on this circuit without the dead-band, with a float read-out and the spiking networks 1
and 8:

| network | alone | with the two spiking networks |
|---|---|---|
| ours (J.d'Arc's training, seed 2, one input matrix per session), J.d'Arc's arithmetic | 0.7469 | 0.7632 |
| the same network in the arithmetic of this circuit, read-out on the second hidden layer only | 0.7418 | 0.7626 |
| the same, read-out also on the 80 filter features, as J.d'Arc's circuit has it | 0.7469 | 0.7632 |
| smallwave's network (their training, seed 11, one input matrix for all sessions) | 0.7375 | 0.7591 |
| smallwave's training with one input matrix per session, 6-bit weights | 0.7420 | 0.7601 |
| the same with 4-bit weights | 0.7391 | 0.7578 |

The float read-out reads about 0.0005 to 0.0015 above the integer circuit. The read-out on the filter features was
left out: it adds 0.0006 in the hybrid and needs a second set of products.

### 4.6 What bounds the accuracy

From the search made for the second entry (float read-out): more spiking networks beside the filter-bank
network give 0.7592 with one, 0.7632 with two, 0.7650 with three, 0.7662 with six; two filter-bank networks with
two spiking networks 0.7663; five with three 0.7690; larger filter-bank networks give nothing. Decoders of these
two kinds, however many, stay below 0.77, and the cell limit allows one filter-bank network and two or three
spiking networks. A read-out of the filter-bank network fitted on the test block itself (five folds) scores the
same as the one fitted on the training data: the loss is in what the networks compute for the later part of a
session, not in the read-out.

## 5. Results

### 5.1 Accuracy

Test R² of the integer model (`pipeline/hybrid_model.py`), read-out fitted on the training and validation blocks:

| session | first entry (three spiking networks) | second entry | third version | this version |
|---|---|---|---|---|
| indy_20160622_01 | 0.7794 | 0.8173 | 0.8176 | 0.8180 |
| indy_20160630_01 | 0.6653 | 0.6868 | 0.6864 | 0.6862 |
| indy_20170131_02 | 0.7701 | 0.7843 | 0.7837 | 0.7833 |
| mean | 0.7383 | 0.7628 | 0.7626 | **0.7625** |

What we checked:

- The Verilog equals the integer model. `tb/run_rtl.sh` on the first 5000 bins of the three test blocks
  (`test_w5000.hex`), repeated after the store was rebuilt: 0 bins differ, every bin in time, 62, 48 and 49 clock cycles per bin, the output
  19 µs after the tick at most at the 5 MHz clock.
- The synthesised netlist (Yosys, with Akshobhya's adder netlist) equals the integer model in a gate-level
  simulation of the first 125 test bins of indy_20160622_01.
- Without input the decoder says nothing: on 5000 bins without events the integer model's R² is -0.002, -0.000
  and -0.001, and the filter-bank part's output is zero.
- A run of the whole pipeline from the data in a clean copy (`pipeline/run_pipeline.sh all`, 17 minutes on one core
  of an Intel Xeon) reproduced every file of `rtl/gen/`, the affine read-outs and the integer models of this
  repository.
- `evaluate/subm.py --check` accepts the repository.

Not done: the Verilog on the whole test blocks (the scores above are the integer model's) and the synthesis view
with LibreLane's Yosys.

### 5.2 Size

Synthesis with Yosys alone (sky130 high-density cells, flattened, no layout), as an estimate before the layout:

| | cells | flip-flops | clock gates |
|---|---|---|---|
| J.d'Arc's design alone | 123 747 | 25 552 | 46 |
| smallwave's SNN-FB | 211 401 | | 536 |
| second entry | 189 139 | 35 645 | 834 |
| third version | 161 159 | 30 899 | 1 026 |
| this version | 162 027 | 30 948 | 666 |

The layout adds buffers for timing and the clock trees: the second entry grew from 189 139 to 264 639 cells.
The challenge's flow counts 175 073 cells after its own synthesis of this version, where each of the 10 048
flip-flops with an enable becomes a flip-flop and a multiplexer, and the layout has 239 692, against the limit of
300 000.

### 5.3 Layout and power

**The second entry** (commit `2c44744`), our layout with the challenge's `flow/harden.sh` at 20 % utilisation:
264 639 cells, die 8.82 mm², no routing violations, setup and hold met at all nine corners (worst hold slack
0.16 ns). Power with `flow/measure.sh` on the first 1000 test bins of each session:

| session | events | clock cycles per bin | power | of it leakage | filter-bank part | spiking part | clock root |
|---|---|---|---|---|---|---|---|
| indy_20160622_01 | 10 670 | 97.4 | 10.23 µW | 0.99 µW | 6.81 µW | 2.96 µW | 0.52 µW |
| indy_20160630_01 | 5 670 | 75.8 | 8.18 µW | 0.99 µW | 5.62 µW | 2.21 µW | 0.40 µW |
| indy_20170131_02 | 3 704 | 72.7 | 8.09 µW | 0.99 µW | 5.61 µW | 2.15 µW | 0.39 µW |
| **mean** | | | **8.83 µW** | 0.99 µW | 6.01 µW | 2.44 µW | 0.43 µW |

The first 1000 bins are busier than the official window of 5000. The dynamic energy per clock cycle is nearly the
same in the sessions (379, 379 and 391 pJ), so the cycle counts of the official window give an estimate: 9.5, 7.9
and 8.1 µW, 8.5 µW in the mean. The split by part is made with `docs/power_split.py` from the per-cell report of
the measurement.

Inside the filter-bank part of indy_20160630_01 (5.62 µW): the neurons of the two layers 2.80 µW, clock
distribution, control and broadcast 1.77 µW, the read-out 0.52 µW, the filter channels 0.35 µW, the store of the
input matrix 0.18 µW. The spiking part (2.21 µW): the neurons 1.34 µW, the rest 0.88 µW.

![The routed core of the second entry](docs/masiha_v2_core_sky130.png)

*The routed core of the second entry (commit `2c44744`) in our layout, 2.96 mm x 2.98 mm, same colours. The two
spiking networks are on the left, the filter-bank network on the right and at the bottom.*

**This version: the netlists compared.** Before the layout we compared the synthesised netlists of the versions
(Yosys, no wires): a gate-level simulation of the first 125 bins of the test block of indy_20160622_01, the power
with OpenSTA and the challenge's correction for the stopped clock. For the second entry the layout draws 2.7
to 2.8 times the dynamic power of its netlist (wires, buffers, clock trees), so the netlist numbers are for
comparison only.

| netlist | clock cycles per bin | dynamic energy per bin | against the second entry |
|---|---|---|---|
| second entry | 94.1 | 13.08 nJ | |
| the filter-bank part on smallwave's circuit with our input store | 78.8 | 10.12 nJ | -23 % |
| with Akshobhya's neuron adder (third version) | 78.8 | 9.44 nJ | -28 % |
| with the dead-band on the fast features | 67.3 | 7.42 nJ | -43 % |
| with the rebuilt configuration store (this version) | 67.3 | 7.41 nJ | -43 % |

The leakage of the netlist falls from 0.66 to 0.58 µW. This window starts at reset, where the filter bank is busier
than later. If the layout scales the netlist of this version as it scaled that of the second entry, the power over the
official window is 5.0 to 5.5 µW (6.2 to 6.5 µW for the third version). The layout of this version gave 5.2 µW
(below).

**This version: layout.** We declare 20 % utilisation. Our layout with the challenge's `flow/harden.sh`, session
indy_20160630_01, five hours on a laptop: 239 692 cells (112 815 tap cells not counted), die 7.99 mm² (2.82 mm x
2.83 mm), no routing violations. Setup slack is 113.4 ns or more and hold slack 0.21 ns or more at the nine corners
(116.7 ns and 0.46 ns at the typical corner). Global routing took one minute and ended without overflow (metal 1 at
37 %, metal 2 at 41 %); detailed routing needed 18 iterations and three hours.

Power with `flow/measure.sh` on the first 1000 test bins of each session, as for the second entry:

| session | events | clock cycles per bin | power | of it leakage | filter-bank part | spiking part | clock root |
|---|---|---|---|---|---|---|---|
| indy_20160622_01 | 10 670 | 67.3 | 6.35 µW | 0.91 µW | 3.37 µW | 2.78 µW | 0.21 µW |
| indy_20160630_01 | 5 670 | 50.5 | 4.91 µW | 0.91 µW | 2.66 µW | 2.11 µW | 0.16 µW |
| indy_20170131_02 | 3 704 | 49.1 | 4.89 µW | 0.91 µW | 2.70 µW | 2.06 µW | 0.15 µW |
| **mean** | | | **5.38 µW** | 0.91 µW | 2.91 µW | 2.32 µW | 0.17 µW |

Real time is met in every bin, the longest latency is 18 µs, and the routed circuit gives the outputs of the
Verilog in the three sessions. Against the second entry on the same bins the filter-bank part draws half (2.91
against 6.01 µW), the spiking part, which is the same circuit, about the same (2.32 against 2.44 µW), and the whole
39 % less. The dynamic energy per clock cycle is 323, 317 and 325 pJ (379, 379 and 391 pJ in the second entry). With
the cycle counts of the official window (62.1, 48.5 and 48.7 per bin) that gives 5.9, 4.7 and 4.9 µW, 5.2 µW in the
mean. For the second entry the same estimate was 8.5 µW and the organisers measured 8.63 µW.

The organisers' evaluation of this version, in their own layout (243 892 cells, 7.88 mm²) over the official window:
5.96, 4.77 and 4.86 µW, 5.20 µW in the mean, with a leakage of 0.90 µW.

What the layouts before it showed, all with the first form of the configuration store (one clock gate per word, 360
small clock trees, a one-hot read-out of the rows):

- At 25 % (die 2.44 mm x 2.45 mm; 207 863 cells without tap cells and hold slack 0.28 ns after the clock tree) the
  global router ran 49 of its 50 congestion iterations in six minutes, took the non-default routing rule from 16
  clock nets of the store, and wrote nothing more in forty minutes. We stopped it. The third version behaved the
  same at 25 %.
- At 20 % (die 2.72 mm x 2.73 mm, 209 014 cells without tap cells) global routing ended without overflow after 27
  minutes and three rounds of iterations (metal 1 at 41 %, metal 2 at 45 %), where the second entry had needed six
  minutes. The repair step after it routes again; there a single iteration ran for more than half an hour. The
  challenge's flow stops a run when global routing and the repair after it take more than eight hours, and this
  run was on its way there. We stopped it after more than two hours in these steps and rebuilt the store.

Two more things were seen in the layout of the third version. Its first run stopped after synthesis: the two
modules that keep their hierarchy had signed ports, which the timing tool's netlist reader does not accept; they
are declared unsigned now. In its second run, clock tree synthesis left a clock gate without its clock, a known
OpenROAD problem that the challenge's flow answers by repeating the run with the clock gates fixed in place. The
runs of this version passed that check.

## 6. Comparison

| | R² | cells after layout | power |
|---|---|---|---|
| baseline of the organisers (official) | 0.7259 | 260 250 | 5.99 µW |
| MASIHA, first entry (official) | 0.7383 | 162 388 | 3.61 µW |
| J.d'Arc GamAM-MLP (official) | 0.7447 | 180 754 | 6.37 µW |
| smallwave SNN-FB (official, the record until 8 December) | 0.7614 | 280 978 | 8.69 µW |
| Akshobhya SNN-FB, lower power (official, the record before this version) | 0.7614 | 271 693 | 7.56 µW |
| MASIHA, second entry (official) | 0.7628 | 265 819 | 8.63 µW |
| this version (official, the power record) | 0.7625 | 243 892 | 5.20 µW |
| this version in our layout (first 1000 test bins) | 0.7625 | 239 692 | 5.38 µW |

## 7. Conclusion

A filter-bank network and two spiking networks under one read-out score 0.76; three published hybrids agree on
that. They differ in what the score costs. Each of the two earlier designs has one lean half: SNN-FB the
filter-bank circuit, ours the spiking networks. The two filter-bank circuits compute nearly the same arithmetic, so
the more accurate network, which has one input matrix per session, could be moved to the leaner circuit without
training it again, and the score stayed. On that circuit most of the remaining work was sending single-step changes
of the fast features to the first layer; a dead-band of two steps removes two thirds of these updates and leaves
the score where it was. In our layout the circuit draws 5.4 µW on the first 1000 test bins, where the second entry
drew 8.8 µW. The organisers measured 5.20 µW over the official window, 31 % below the record before it.

## Reproducing

```
pipeline/run_pipeline.sh all <data_dir>       # trains both parts, fits the read-out, writes rtl/gen/ (about 30 min, one core)
python3 pipeline/hybrid_model.py models <session> <data_dir>/<session>.npz <out.txt of the testbench>
```

The first command needs Python with PyTorch and NumPy. The second compares a simulation of the challenge's
testbench (`tb/run_rtl.sh`) with the integer model, bin by bin.

## Files

| file | content |
|---|---|
| `rtl/neat_decoder.v` | the top level: events, configuration ranges, sum of the two outputs |
| `rtl/neat_fb.v` | the filter-bank part: smallwave's filter-bank circuit and Akshobhya's neuron adder, with our input store, dead-band, interface and output (the header lists what is whose) |
| `rtl/neat_snn.v`, `rtl/neat_neuron.v` | the spiking part (our first entry's decoder and neuron) |
| `rtl/neat_clkgate.v` | the clock gate model for simulation |
| `rtl/neat_hold.v` | delay cells for hold time behind the registers on the ungated clock |
| `rtl/gen/<session>/` | generated constants and weights (identical for the sessions), the session's image and affine read-out |
| `pipeline/snn_train.py`, `pipeline/snn_m2.py`, `pipeline/gen_rtl.py`, `pipeline/export.py`, `pipeline/cells/` | training, integer model and generator of the spiking part (first entry) |
| `pipeline/fb_train.py` | training of the filter-bank network (J.d'Arc's `pipeline/train.py`; it stops after the network and saves it) |
| `pipeline/fbs_int.py` | integer model of the filter-bank part (functions of smallwave's `pipeline/intfb.py`, the dead-band and the read-out) |
| `pipeline/hybrid_export.py` | the joint read-out |
| `pipeline/hybrid_gen.py` | the generated files of a session: both parts' constants, the ROM columns of the filter-bank network, the image |
| `pipeline/hybrid_model.py` | the integer reference of the whole decoder and the comparison with a simulation |
| `models/` | the trained networks and integer models of this repository's `rtl/gen/` |
| `docs/masiha_entry3_core_sky130.png`, `docs/masiha_v2_core_sky130.png` | pictures of the routed core of this version and of the second entry, from our layouts; not part of the circuit or the pipeline |
| `docs/power_split.py` | the split of a power measurement by part (section 5.3); uses the challenge's `flow/tools` |

## Licence and credit

Apache-2.0 (`LICENSE`). This design builds on four published works, all Apache-2.0, and says here what it took:

- **smallwave, SNN-FB** ([repository](https://github.com/joeldanphilip/neat-submission), commit `346d5d8`): the
  filter-bank circuit `rtl/hyb_fb.v` (in `rtl/neat_fb.v`: filter channel, neuron, change-only updates, read-out
  products), the integer model `pipeline/intfb.py` (in `pipeline/fbs_int.py`) and the style of the ROM columns of
  `pipeline/gen_fb.py` (in `pipeline/hybrid_gen.py`). Their idea of a spiking network and a filter-bank network
  under one read-out is the same as ours; we read their repository before building our second version.
- **Akshobhya, SNN-FB, lower power**
  ([repository](https://github.com/noahwithoutark22/neat-snnfb-lowpower-akshobhya), commit `64db8d9`): the adder of
  the filter-bank neuron as a netlist (`neat_fb_nrn_cone` in `rtl/neat_fb.v`), and their measurement of SNN-FB,
  which showed where its power goes.
- **J.d'Arc, GamAM-MLP (Delta-Event PoT3)** (`submissions/jdarc_1` of the
  [challenge repository](https://github.com/neat-symposium/neat-open-hardware-challenge)): the filter-bank network
  and its training (`pipeline/fb_train.py`). Our first two versions also used their circuit.
- **The organisers' baseline**: the spiking part is built on it.

Ours: the two sparse spiking networks with one clock gate per neuron (first entry), the input matrix per session
on the filter-bank circuit, the dead-band on the fast features, the observation that the trained network moves
between the two filter-bank circuits, the joint read-out and its fit, and the combination.
