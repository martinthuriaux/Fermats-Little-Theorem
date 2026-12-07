# First checks, 7 December 2026

Small model on a 2-core cloud CPU: d_model 64, d_mlp 256, 4 heads, one layer, seed 0. Otherwise the defaults: AdamW with lr 1e-3, weight decay 1, full batch, and 30% of the exponents for training (each with every base). Both runs use 3-digit exponents.

```bash
python -m fermat_mi.train --task power --p 11 --n-digits 3 --d-model 64 --d-mlp 256 --steps 4000 --eval-every 50
python -m fermat_mi.train --task power --p 7  --n-digits 3 --d-model 64 --d-mlp 256 --steps 1000 --eval-every 100
python -m fermat_mi.analysis runs/power_p7_d3_s0
```

The p = 7 run was set for 10,000 steps, stopped after step 1,000 and analysed at that checkpoint. With full batches and no learning-rate decay, `--steps 1000` follows the same trajectory.

| | a^k mod 11 | a^k mod 7 |
|---|---|---|
| train / test examples | 3,000 / 7,000 | 1,800 / 4,200 |
| first logged step with test accuracy ≥ 99% | 150 | 400 |
| test accuracy when analysed | 100% (step 4,000) | 100% (step 1,000) |
| CPU time | 291 s for 4,000 steps | 75 s for 1,000 steps |

## Which inputs the answer depends on

For each test example, one input was replaced by a different random value. The table compares how often the model's answer changed with how often the true answer changed.

| input | rule weight, p = 11 | model, p = 11 | truth, p = 11 | rule weight, p = 7 | model, p = 7 | truth, p = 7 |
|---|---|---|---|---|---|---|
| base a | – | 0.809 | 0.809 | – | 0.705 | 0.705 |
| hundreds d2 | 0 | 0.000 | 0.000 | 4 | 0.493 | 0.493 |
| tens d1 | 0 | 0.000 | 0.000 | 4 | 0.497 | 0.497 |
| units d0 | 1 | 0.811 | 0.811 | 1 | 0.637 | 0.637 |

Accuracy on the modified inputs stayed at 1.000 in every row. For p = 11, the model ignores the tens and hundreds digits completely, as Fermat predicts (they have weight 0 in k mod 10). For p = 7, its answer depends on each input exactly as often as the true answer does.

This is behavioural evidence only. Any correct model must match the truth on these numbers. The mechanistic tests in the roadmap are what can tell how it computes k mod (p − 1).

## Attention from "=" (mean over test examples)

p = 11: head 2 attends to the units digit (0.96) and head 3 to the base (0.95). Heads 0 and 1 split their attention between the base and the units digit. The tens and hundreds digits get about 1% each.

p = 7: heads 0 and 2 spread attention almost evenly over the base and the three digits (0.22–0.27 each). Head 1 attends to the base (0.64) and the units digit (0.32). Head 3 attends mostly to the base (0.58).

## When each base was learned (p = 7)

The first logged step at which each base reached 99% test accuracy, with evaluations every 100 steps:

| base | order mod 7 | needs | step |
|---|---|---|---|
| 1 | 1 | nothing | 100 |
| 6 | 2 | k mod 2 (the parity of d0) | 100 |
| 2, 4 | 3 | k mod 3 (the digit sum mod 3) | 300 |
| 3, 5 | 6 | both | 400 |

This is the order the staircase hypothesis predicts. It comes from one seed with coarse logging, though, and "k mod 2 is easier than k mod 3" explains it just as well. Treat it as a lead.

## Grokking

Neither run grokked: test accuracy rose together with train accuracy. To study delayed generalisation, try a smaller training fraction (`--frac-train 0.1` or lower), 4-digit exponents, the full-size model, or the a·k control.
