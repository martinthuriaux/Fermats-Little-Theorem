# Does a one-layer transformer learn Fermat's little theorem?

We train small transformers to compute a<sup>k</sup> mod p, with the exponent k written as four decimal digits (3<sup>2026</sup> mod 7 is fed in as the tokens `3 2 0 2 6 =`), and reverse-engineer how they find the answer. The results are written up in a blog post: [martinthuriaux.github.io/Fermats-Little-Theorem](https://martinthuriaux.github.io/Fermats-Little-Theorem/) (source in [`docs/index.md`](docs/index.md)).

The five findings of the post:

1. **The model uses only k mod (p − 1).** A few directions in its activations carry everything the answer needs: keeping only them, and taking the rest from another problem, leaves 99–100% of answers right.
2. **It splits k mod (p − 1) into small clocks**, the residues of the answer's position on the clock of powers of a primitive root, as the Chinese remainder theorem allows (c mod 2 and c mod 3 at p = 7), each in its own directions.
3. **Small clocks that depend on fewer digits are learned first:** k mod 2, 4 and 5 (the last one or two digits) before k mod 3 (all four digits).
4. **Attention reads the last digits and the MLP computes k mod 3.**
5. **The readout adds one vote per small clock** instead of combining them into one position.

## Reproduce the findings

```bash
git clone https://github.com/martinthuriaux/Fermats-Little-Theorem.git
cd Fermats-Little-Theorem
pip install -e ".[notebook]"
jupyter lab notebooks/reproduce_findings.ipynb
```

Python 3.10 or later. The notebook [`notebooks/reproduce_findings.ipynb`](notebooks/reproduce_findings.ipynb) trains all 22 models of the post on your computer (a<sup>k</sup> mod p for p = 7, 11, 13, 17 and 31 with three seeds each, and two controls), then runs every test, in one section per finding, with an explanation of each test and of how to read its result, and the figures.

- **Time.** Training is the slow part: from several hours to a day or more on a laptop CPU, depending on the number of cores, mostly for p = 17 and p = 31; much less with a GPU. The notebook measures your computer's speed and prints an estimate first. Training can be interrupted and restarted; finished runs are kept. The tests then take about half an hour.
- **Device.** `DEVICE = "auto"` trains on an NVIDIA GPU if there is one, else on Apple's GPU (`mps`), else on the CPU. On Linux without a GPU, installing the CPU build of PyTorch first is a much smaller download: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- **Quick try-out.** `QUICK = True` trains one model of a<sup>k</sup> mod 7 and one of each control, and runs every section on them.

The trained models go to `runs/` and the results (CSV tables and figures) to `results/`; both are ignored by git.

## Train one model from the command line

```bash
python -m fermat_mi.train --task power --p 7 --steps 3000 --eval-every 20   # a^k mod 7, as in the post
python -m fermat_mi.train --help                                            # every option
```

The model is one transformer layer without LayerNorm, as in Nanda et al. (2023): d_model 128, 4 attention heads, an MLP of 512 ReLU neurons, AdamW with learning rate 10<sup>−3</sup> and weight decay 1, full batch, 30% of the exponents for training (each with every base). A run folder `runs/<name>/` holds `config.json` (every setting), `split.npz` (the train/test split), `metrics.jsonl` (losses and accuracies, including the accuracy of each base on unseen problems, at every evaluation) and `ckpts/step_XXXXXX.pt` (the weights).

## Look inside a model

```python
import torch
from fermat_mi.analysis import load_run

run = load_run("runs/power_p7_s0")            # last checkpoint, with the exact data and split
tokens = torch.as_tensor(run.data.tokens[run.data.test_idx[:512]])
logits, cache = run.model.run_with_cache(tokens)
cache["blocks.0.mlp.hook_post"].shape         # the 512 neurons at every position: (batch, position, 512)
```

Hook and parameter names follow TransformerLens (`hook_embed`, `blocks.0.attn.hook_pattern`, `blocks.0.hook_resid_mid`, `blocks.0.mlp.hook_post`, ...); `run.model.hook_names()` lists them all.

## Layout

```
src/fermat_mi/
  data.py           tasks (a^k mod p, the controls a·k mod p and a·b mod p), tokens, train/test split
  model.py          the transformer, with hooks for caching and patching
  train.py          training loop and command line
  analysis.py       load runs and their metrics; first-pass checks
  clock.py          the clock of a prime, its small clocks, and which digits each base needs
  experiments.py    the runs of the post, training the missing ones, saving test results
  interventions.py  DAS, swaps, keeping and erasing small clocks, probes (Findings 1, 2 and 4)
  timing.py         when each base is learned (Finding 3)
  readout.py        mixing of small clocks and votes (Finding 5)
  plots.py          the notebook's figures
notebooks/          reproduce_findings.ipynb
docs/               the blog post (GitHub Pages)
tests/              pytest suite (about 15 s on a CPU)
```

## References

- Nanda et al. (2023). Progress measures for grokking via mechanistic interpretability. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Geiger et al. (2024). Finding alignments between interpretable causal variables and distributed neural representations. [arXiv:2303.02536](https://arxiv.org/abs/2303.02536)
- Nguyen (2026a). The discrete-log clock: how a transformer learns modular multiplication. [arXiv:2606.17399](https://arxiv.org/abs/2606.17399)
- Nguyen (2026b). The factorization was the circuit: Chinese remainder theorem in transformers. [arXiv:2612.14046](https://arxiv.org/abs/2612.14046)
- Charton (2024). Learning the greatest common divisor: explaining transformer predictions. [arXiv:2308.15594](https://arxiv.org/abs/2308.15594)
