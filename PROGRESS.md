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

## Now running

16 seeds of the 75 % sparse 4-bit members, to choose the best two or three.
