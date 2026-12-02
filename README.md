# MASIHA: three sparse recurrent SNNs of 96 neurons with a clock gate per neuron

A spiking decoder, placed and routed once for the three sessions: 96 inputs, three recurrent networks of 96 leaky
integrate-and-fire neurons each, trained separately, and one read-out that sums them with three leaky integrators
per axis. Three quarters of the hidden weights are zero, and a membrane is clocked only in the cycles that change it.

| | baseline | this design |
|---|---|---|
| test R², mean of the three sessions | 0.7259 | 0.7383 (integer model, see "Numbers") |
| average power | 5.99 µW (measured) | about 2.8 µW (our estimate, see below) |
| hidden neurons | 256 | 288 |
| nonzero hidden weights | 56 900 | 13 800 |

**What we measured and what we did not.** We have no computer for the challenge's place-and-route flow. The accuracy
is that of the integer model on the whole test blocks. The Verilog was simulated on the whole test blocks of two
sessions and on the first 38 000 bins of the third, and equals the integer model on every bin. The power is an
estimate from a synthesised netlist without layout, relative to the same estimate of the baseline. The organisers'
evaluation gives the real numbers.

An earlier design of ours (two dense members, 8-bit weights, 0.7375, estimated at about 4.1 µW) is the commit
`86ae159` of this repository.

## What this design takes from the baseline, and what it changes

This design is built on the baseline of the organisers (`submissions/baseline/` of the challenge repository,
Apache-2.0). The circuit, the training code and the scripts are theirs, except for the changes below.

| | baseline | this design |
|---|---|---|
| hidden layer | 2 members of 128 neurons, trained side by side | 3 members of 96 neurons, each trained in a run of its own |
| training steps | 1500 | 3000 |
| hidden weights | integers from -127 to 127 | multiples of 16, and three quarters of every matrix are zero |
| membrane clock | one clock gate per member | one clock gate per neuron |
| read-out weights W2 | 8 bits | 12 bits |
| read-out fit | ridge on the integrators' responses, penalty 1.0 | ridge on the responses after the output high-pass, penalty 0.3 |
| configuration image | 448 words | 936 words (bias row in bytes, then two 12-bit weights per word) |

**Sparse weights on a coarse grid** (`pipeline/snn_train.py --w_step 16 --sparsity 0.75`). During training the
weights are rounded to multiples of 16, and the smallest weights of every matrix are set to zero; their share rises
to three quarters over the first 70 % of the steps. The weights that remain are large: 80, 96, 112 or 127 with
either sign. (The grid's largest value is 128. The circuit holds it as 127, the limit of its 8-bit weights; the
integer model and all our numbers use 127.) The ROM columns shrink from 137 000 cells to 31 000.

**A clock gate per neuron** (`rtl/neat_decoder.v`). A weight of zero does not change a membrane, so the neuron's
clock gate stays closed in that cycle: for a ROM row when the neuron's weight in that row is zero, for the bias row
when its bias byte is zero, and for the leak cycle while 0 <= v < 2^K1 (then the leak is zero and the neuron cannot
fire). In those cycles the neuron's adder does not see the bias or leak select either. The function is unchanged:
the Verilog gives the outputs of the integer model bit for bit. The gates hang on the core clock, so the membranes
have the clock depth they have in the baseline.

**Longer training, 12-bit read-out, the fit behind the high-pass.** As in our earlier design: 3000 training steps
(members of 96 neurons score 0.712 alone against 0.698 after 1500 steps, with dense weights); read-out weights of 12
bits (8 bits cost 0.009 to 0.022 on an ordinary seed pair); and the read-out is fitted on the responses after the
output high-pass.

## What the sparsity costs, and what it saves

Test R² of pairs of members with the seeds 5 and 12 (3000 steps, unquantised read-out):

| hidden weights | test R² | hidden spikes per bin |
|---|---|---|
| integers, dense | 0.7376 | 9 |
| multiples of 16, dense | 0.7313 | 9 |
| multiples of 16, 50 % zero | 0.7232 | 9 |
| multiples of 16, 75 % zero | 0.7258 | 8 |
| multiples of 16, 87.5 % zero | 0.6941 | 7 |
| multiples of 16, 75 % zero, no bias row | 0.7096 | 10 |

Holding the grid's largest value as 112 instead of 127 in the circuit (without training again) lowers the netlist
power by 3 % and the score of this design to 0.7347, so we kept 127. Narrower membranes do not work: with 12-bit membranes (weights to 31, threshold 64) the pair scores 0.714 and fires
twice as often, and with 10-bit membranes 0.664. A pool of 16 seeds of the chosen kind (75 % zero) gives:

| members | mean test R² | best |
|---|---|---|
| 1 | 0.707 | 0.7139 |
| 2 (120 pairs) | 0.7245 | 0.7322 |
| 3 (560 triples) | 0.7309 | 0.7387 (seeds 1, 8, 9: this design) |
| 16 | 0.7387 | |

## What was chosen on the test block, and what was not

- **The seeds were chosen on the test block**, as RULES.md (section 5) allows: the best of the 560 triples of the
  seeds 1 to 16. 559 of the 560 triples score above the baseline's 0.7259.
- **The number of training steps** (3000) was chosen with the test block in view, on our earlier dense design.
- **The share of zeros and the grid of 16** were chosen from the table above, which is test R² of one seed pair.
- **The ridge penalty 0.3 was chosen on the validation block**, with dense members trained for 1500 steps.

## Numbers

| session | test R² | hidden spikes per bin | clock cycles per bin (first 5000 bins) |
|---|---|---|---|
| indy_20160622_01 | 0.7794 | 14.0 | 43.5 |
| indy_20160630_01 | 0.6653 | 10.4 | 32.0 |
| indy_20170131_02 | 0.7701 | 12.5 | 32.7 |
| **mean** | **0.7383** | | |

The test R² is that of the integer model (`pipeline/snn_m2.py`) over the whole test blocks. Checks we ran:

- **The pipeline gives the same weights on every run.** `run_pipeline.sh all` on the sandbox data gave the weights
  of the members that we had trained for the choice of the seeds. On the same computer (Intel Xeon, held to AVX2 as
  in the baseline's pipeline) the baseline's own pipeline gave the organisers' `model.pt` bit for bit.
- **The Verilog equals the integer model.** `tb/run_rtl.sh` on `test_full.hex`: indy_20160630_01 (107 444 bins,
  R² 0.6653) and indy_20170131_02 (52 116 bins, R² 0.7701) in full, every bin in time, 0 bins differ from the
  integer model. Of indy_20160622_01 the first 38 000 of 132 745 bins were simulated when we stopped: 0 bins differ.
  On `test_w5000.hex` all three sessions pass (5000 of 5000 bins in time, 0 differ).
- **The synthesised netlist equals the Verilog.** The design was synthesised with Yosys (OSS CAD Suite) to sky130
  cells, with `NEAT_SYNTH` defined. A simulation of that netlist with the cell models of the PDK gave the outputs of
  the Verilog on the first 500 test bins of each session.
- **Empty stream.** The integer model on 5000 bins without events gives an R² of -0.002, -0.005 and -0.001.
- `evaluate/subm.py --check` accepts the folder.

Not done: the rest of indy_20160622_01 in Verilog, the synthesis view with LibreLane's Yosys, the layout and the
power measurement.

## The power estimate

We synthesised the baseline and this design in the same way (Yosys, sky130_fd_sc_hd, no layout), simulated both
netlists on the first 500 test bins of each session with the challenge's testbench, counted the toggles of every
pin with `flow/tools/vcd_toggles`, and let OpenSTA compute the power with these activities and an ideal clock
(`flow/tools/power_sta.tcl` without the parasitics). The always-on root of the clock (the enable register, the tick
register and the two first clock gates) is left out on both sides, because OpenSTA counts it as if the clock never
stopped. The estimate is the baseline's measured power times the ratio of the two results.

| session | baseline, no layout | this design, no layout | ratio | baseline, measured | estimate |
|---|---|---|---|---|---|
| indy_20160622_01 | 3.35 µW | 1.60 µW | 0.48 | 7.15 µW | 3.4 µW |
| indy_20160630_01 | 3.13 µW | 1.44 µW | 0.46 | 5.35 µW | 2.5 µW |
| indy_20170131_02 | 2.99 µW | 1.41 µW | 0.47 | 5.47 µW | 2.6 µW |
| **mean** | | | | **5.99 µW** | **2.8 µW** |

The estimate has no wires, no clock trees, no buffers and no glitches. It assumes that these scale as in the
baseline. Two things differ from the baseline and are not in the estimate: this design has no clock tree behind
the membrane gates (a gate drives the 14 flip-flops of its neuron) and a much smaller ROM to buffer, which should
lower the power; and its 288 additional clock gates on the core clock may need more hold cells, which would raise
it. Of the 1.44 µW of indy_20160630_01, 0.47 µW is leakage, 0.2 µW of it in the 23 000 configuration flip-flops.

After synthesis this design has 123 500 cells where the baseline has 205 000 with the same script (the baseline's
layout has 260 250). It has 27 665 flip-flops and 1 249 clock gates.

## Run it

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
| `rtl/neat_decoder.v` | one clock gate per neuron in place of one per member; parameter `WB` (width of W2), configuration words of two weights each, integrators of WB + 4 + K2 bits |
| `pipeline/snn_train.py` | `--w_step` (grid of the hidden weights) and `--sparsity` (share of zeros); the saved weights are those of the circuit |
| `pipeline/run_pipeline.sh` | seeds 1, 8 and 9, one training run per member, 3000 steps, `--w_step 16 --sparsity 0.75`, `--w_bits 12`, `--lam 0.3` |
| `pipeline/export.py` | joins the members of several runs; `--w_bits`; the fit passes the high-pass |
| `pipeline/snn_m2.py` | `w_bits` in the integer model and in the quantisation; high-pass in the features of the fit |
| `pipeline/gen_rtl.py` | `NEAT_WB`, the new layout of the image |
| `pipeline/check_bitexact.py` | passes `w_bits` to the integer model |

`rtl/neat_neuron.v`, `rtl/neat_clkgate.v` and `pipeline/cells/` are unchanged.

## Licence

Apache-2.0, as the baseline it is built on (`LICENSE`).
