# fermat-mi

Does a small transformer trained on modular powers discover **Fermat's little theorem**, and can we see the theorem inside the network?

Nanda et al. (2023) reverse-engineered a one-layer transformer trained on (a + b) mod 113 and found that it adds using discrete Fourier transforms. Here the model learns a^k mod p instead, and we test, behaviourally and mechanistically, whether it uses the fact that the answer depends on k only through k mod (p − 1).

## The task, on one example

3^2026 mod 7, with the exponent written as 4 digits:

| position | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| token | `a=3` | `2` | `0` | `2` | `6` | `=` |
| meaning | the base | thousands | hundreds | tens | units | answer here |

The model gives its answer at `=`. Here it should say 4: Fermat gives 3^6 ≡ 1 (mod 7), so only 2026 mod 6 = 4 matters, and 3^4 = 81 = 11 × 7 + 4.

Two choices make the test sharp:

- **The exponent is given as digits**, so the model has to compute something from them; it never sees k as one token.
- **The split is by exponent.** 30% of the exponents are used for training, each with every base; the rest appear only in the test set. Getting an unseen exponent right requires a rule.

Labels come from Python's `pow(a, k, p)`. The theorem is never used to make the data; the tests check that the labels obey it anyway.

## What the theorem predicts

With k = d3·1000 + d2·100 + d1·10 + d0, we get k mod (p − 1) = Σ d_j · (10^j mod (p − 1)) mod (p − 1). A model that uses the theorem should therefore weight the digits like this:

| task | d3 | d2 | d1 | d0 | in words |
|---|---|---|---|---|---|
| a^k mod 11 | 0 | 0 | 0 | 1 | only the units digit matters |
| a^k mod 7 | 4 | 4 | 4 | 1 | d0, and (d1 + d2 + d3) mod 3 |
| a^k mod 13 | 4 | 4 | 10 | 1 | d0, d1, and (d2 + d3) mod 3 |
| a·k mod 7 (control) | 6 | 2 | 3 | 1 | every digit, each with its own weight |

The control task has the same inputs but a different rule (k enters through k mod p), so the same probes should find different weights there.

## Install

```bash
git clone https://github.com/<your-username>/fermat-mi.git
cd fermat-mi
pip install -e ".[dev,plot]"
```

Python 3.10 or later. On Linux without a GPU, install the CPU build of PyTorch first, a much smaller download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

**On a Mac with Apple silicon** the standard install above works. `--device auto` uses the CPU; `--device mps` uses the Apple GPU, which is not always faster for models this small, so time a short run with each first:

```bash
python -m fermat_mi.train --task power --p 7 --n-digits 3 --steps 200 --eval-every 200 --device cpu --run-name speed_cpu
python -m fermat_mi.train --task power --p 7 --n-digits 3 --steps 200 --eval-every 200 --device mps --run-name speed_mps
```

The quick check and 3-digit runs are laptop-sized. The full runs (4-digit exponents, d_model 128, 40,000 full-batch steps) are better on a GPU such as Colab's, or left running overnight.

## Train and look

```bash
# quick check, small model, runs on a CPU in a few minutes
python -m fermat_mi.train --task power --p 11 --n-digits 3 --d-model 64 --d-mlp 256 --steps 4000 --eval-every 50

# first-pass analysis of that run; --plot saves the training curves into the run folder
python -m fermat_mi.analysis runs/power_p11_d3_s0 --plot

# main settings (Nanda et al.'s: 1 layer, d_model 128, 4 heads, d_mlp 512, ReLU, no LayerNorm,
# AdamW lr 1e-3, weight decay 1, full batch, 30% train, 40k steps); use a GPU
python -m fermat_mi.train --task power --p 7

# every option
python -m fermat_mi.train --help

# tests (about 10 s on a CPU)
pytest
```

Each run folder `runs/<name>/` holds:

- `config.json`: every setting, the model configuration, dataset sizes and library versions
- `split.npz`: the exact train/test split
- `metrics.jsonl`: train and test loss and accuracy, test accuracy for each base, and the weight norm, every `--eval-every` steps
- `ckpts/step_XXXXXX.pt`: the weights every `--ckpt-every` steps, for following how the mechanism forms during training

## On Google Colab

Choose a GPU runtime (Runtime → Change runtime type), then:

```python
!git clone https://github.com/<your-username>/fermat-mi.git
%cd fermat-mi
!pip install -q -e ".[plot]"
!python -m fermat_mi.train --task power --p 7 --device cuda
```

## Looking inside a model

```python
import torch
from fermat_mi.analysis import load_run

run = load_run("runs/power_p7_d4_s0")        # last checkpoint; load_run(..., step=2000) for an earlier one
model, data = run.model, run.data
tokens = torch.as_tensor(data.tokens[data.test_idx[:512]])

logits, cache = model.run_with_cache(tokens)
cache["blocks.0.attn.hook_pattern"].shape    # (batch, head, query position, key position)

# activation patching: run on `tokens`, but with the attention output computed on other inputs
other = torch.as_tensor(data.tokens[data.test_idx[512:1024]])
_, other_cache = model.run_with_cache(other)
patched = model.run_with_hooks(tokens, [("blocks.0.hook_attn_out", lambda x, hook: other_cache[hook.name])])
```

Hook and parameter names mirror TransformerLens (`hook_embed`, `blocks.0.attn.hook_q`, `blocks.0.attn.hook_pattern`, `blocks.0.mlp.hook_post`, `blocks.0.hook_resid_post`, ...); `model.hook_names()` lists them all.

## Layout

```
src/fermat_mi/
  data.py       tasks, tokens, train/test split, digit weights, multiplicative order
  model.py      the transformer, with hooks for caching, ablation and patching
  train.py      training loop and command line; logs metrics and checkpoints
  analysis.py   load runs; accuracy per base, resample ablation per input, attention; plots
tests/          data, model, and an end-to-end training run
notes/          dated notes on runs and findings
scripts/main_experiments.sh
                the planned grid: p = 7, 11, 13, the a·k control and (a+b) mod 113, 3 seeds each
```

## Notes

- [First checks, 7 December 2026](notes/2026-12-07-first-checks.md): small CPU runs for p = 11 and p = 7, with resample ablation, attention and when each base was learned.

## Roadmap

1. **Behaviour.** The grid in `scripts/main_experiments.sh`: does the model get unseen exponents right, for which primes, and after how many steps?
2. **Which inputs matter.** Resample ablation and attention per input (in `analysis.py`), compared with the digit weights above. Then measure the weights directly: change one digit and see how the model's internal k mod (p − 1) moves.
3. **What is represented.** Linear probes for k mod (p − 1), k mod 2 and k mod 3 on the residual stream, with control probes.
4. **Causal tests.** Interchange interventions: patch in activations from an input with a different k mod (p − 1) and check that the output changes as the theorem says. Distributed alignment search where the variable is spread over many directions.
5. **One rule or one per base.** Does a single representation of k mod (p − 1) serve every base, or does each base track its own period, its multiplicative order (a divisor of p − 1)? Swap representations across bases.
6. **Grokking.** Test accuracy per base over training. For p = 7, base 6 has order 2 (needs only k mod 2), bases 2 and 4 have order 3 (need k mod 3), and bases 3 and 5 have order 6 (need both). If the network builds the two pieces separately, accuracy should rise in steps; `metrics.jsonl` logs exactly this.
7. **Architecture.** The same tests on an MLP.

## References

- Nanda et al. (2023). Progress measures for grokking via mechanistic interpretability. https://doi.org/10.48550/arXiv.2301.05217
- Power et al. (2022). Grokking: Generalization beyond overfitting on small algorithmic datasets. https://doi.org/10.48550/arXiv.2201.02177
- Zhong, Liu, Tegmark, Andreas (2023). The Clock and the Pizza: Two stories in mechanistic explanation of neural networks. https://doi.org/10.48550/arXiv.2306.17844
- Gromov (2023). Grokking modular arithmetic. https://doi.org/10.48550/arXiv.2301.02679
- Geiger et al. (2023). Finding alignments between interpretable causal variables and distributed neural representations. https://doi.org/10.48550/arXiv.2303.02536
- Wu et al. (2024). pyvene: A library for understanding and improving PyTorch models via interventions. https://doi.org/10.18653/v1/2024.naacl-demo.16
- Charton (2023). Learning the greatest common divisor: explaining transformer predictions. https://doi.org/10.48550/arXiv.2308.15594
- Africa, Kapoor, Sorg, Mishra (2025). Learning modular exponentiation with transformers. https://doi.org/10.48550/arXiv.2506.23679
- Nguyen (2026). The discrete-log clock: how a transformer learns modular multiplication. https://doi.org/10.48550/arXiv.2606.17399
