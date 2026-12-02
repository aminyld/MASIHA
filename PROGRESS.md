# Low-power variant: work in progress

Branch `low-power`. The verified entry is on `main`. Target: below 3 µW, score as high as possible.

**State of this branch:** the Verilog and the training script hold the new techniques. The generated files
(`rtl/gen/`, `models/`) and `README.md` are still those of `main` and will be replaced by the final design.

## Techniques

1. **4-bit hidden weights** (multiples of 16), membranes unchanged at 14 bits. `pipeline/snn_train.py --w_step 16`.
2. **Sparse hidden weights**: the smallest 75 % of the weights of every matrix are zero. `--sparsity 0.75`.
3. **One clock gate per neuron** (`rtl/neat_decoder.v`): a membrane is clocked only in the cycles that change it.
   A weight of zero leaves it as it is, and so does the leak cycle while 0 <= v < 2^K1. The function is unchanged:
   the Verilog gives the outputs of the integer model.
4. **Quiet adders**: a neuron that is not clocked does not see the bias or leak select.

## Measurements so far (seeds 5 and 12, 3000 steps, two members of 96 neurons)

| variant | test R² | hidden spikes per bin |
|---|---|---|
| 8-bit weights (entry on `main`) | 0.7376 | 9 |
| 4-bit weights | 0.7313 | 9 |
| 4-bit, 50 % zeros | 0.7232 | 9 |
| 4-bit, 75 % zeros | 0.7258 | 8 |
| 4-bit, 87.5 % zeros | 0.6941 | 7 |
| 4-bit, 75 % zeros, no bias row | 0.7096 | 10 |
| 6-bit weights, 12-bit membranes | 0.714 | 16 |
| 4-bit weights, 10-bit membranes | 0.664 | 50 |

The pair of seeds 5 and 12 was chosen for the 8-bit design, so the other rows are not at their best seeds.

Power without layout (Yosys netlist, 500 bins of indy_20160630_01, OpenSTA, always-on root clock left out):

| design | netlist power | relative to the baseline |
|---|---|---|
| baseline | 3.13 µW | 1.00 |
| entry on `main` | 2.13 µW | 0.68 |
| 4-bit, 75 % zeros, clock gate per neuron, quiet adders | 0.93 µW | 0.30 |

Scaled to the baseline's measured power, the last row is about 1.7 µW over the three sessions for two members, and
about 2.5 µW for three members. These are estimates: nothing here is placed and routed.

## Pool of 16 seeds (4-bit weights, 75 % zeros, 96 neurons, 3000 steps)

| members | mean test R² | best |
|---|---|---|
| 1 | 0.707 | 0.7139 (seed 1) |
| 2 (120 pairs) | 0.7245 | 0.7322 (seeds 1, 9) |
| 3 (560 triples) | 0.7309 | 0.7387 (seeds 1, 8, 9) |
| 4 (300 of the quadruples) | 0.7343 | 0.7398 |
| 16 | 0.7387 | |

The sparse members level off near 0.74. The dense 8-bit members level off near 0.745 (16 members).

**Chosen design:** three members (seeds 1, 8, 9), estimated at about 2.5 µW. The clock gates of the neurons now
hang on the core clock directly (not behind a group gate), which keeps the clock depth of the baseline.

## Now running

The full pipeline of the chosen design, the simulation of its Verilog, and the power estimate on the three sessions.
