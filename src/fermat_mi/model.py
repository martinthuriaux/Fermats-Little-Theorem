"""A small decoder-only transformer with hooks for interpretability.

Architecture (defaults follow Nanda et al., 2023): learned token and position
embeddings; ``n_layers`` blocks of attention then MLP, each added to the
residual stream; ReLU MLP; no LayerNorm unless ``normalization=True``; untied
unembedding; causal attention.

Parameter names and shapes, and the names of the hook points, mirror
TransformerLens (W_E, W_pos, blocks.0.attn.W_Q, blocks.0.attn.hook_pattern, ...),
so analysis code written for it needs few changes.

Every intermediate activation passes through a ``HookPoint``. A hook is a
function ``fn(activation, hook)`` that returns None to only look, or a tensor of
the same shape to replace the activation (ablation, activation patching):

    logits, cache = model.run_with_cache(tokens)
    cache["blocks.0.attn.hook_pattern"]          # (batch, head, query pos, key pos)

    def zero_head_0(z, hook):                    # z: (batch, pos, head, d_head)
        z = z.clone()
        z[:, :, 0] = 0
        return z

    model.run_with_hooks(tokens, [("blocks.0.attn.hook_z", zero_head_0)])
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HookFn = Callable[[torch.Tensor, "HookPoint"], Optional[torch.Tensor]]


class HookPoint(nn.Module):
    """Identity layer through which an activation can be read or replaced."""

    def __init__(self) -> None:
        super().__init__()
        self.name = ""
        self.fns: List[HookFn] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for fn in self.fns:
            out = fn(x, self)
            if out is not None:
                if out.shape != x.shape:
                    raise ValueError(
                        f"hook on {self.name} returned shape {tuple(out.shape)}, expected {tuple(x.shape)}"
                    )
                x = out
        return x


@dataclass
class ModelConfig:
    d_vocab: int
    d_vocab_out: int
    n_ctx: int
    n_layers: int = 1
    d_model: int = 128
    n_heads: int = 4
    d_head: Optional[int] = None  # default: d_model // n_heads
    d_mlp: int = 512
    act_fn: str = "relu"
    normalization: bool = False

    def __post_init__(self) -> None:
        if self.d_head is None:
            if self.d_model % self.n_heads:
                raise ValueError("d_model must be divisible by n_heads (or set d_head)")
            self.d_head = self.d_model // self.n_heads
        if self.act_fn not in ("relu", "gelu"):
            raise ValueError(f"act_fn must be relu or gelu, got {self.act_fn!r}")


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        H, D, E = cfg.n_heads, cfg.d_model, cfg.d_head
        self.d_head = E
        self.W_Q = nn.Parameter(torch.randn(H, D, E) / math.sqrt(D))
        self.W_K = nn.Parameter(torch.randn(H, D, E) / math.sqrt(D))
        self.W_V = nn.Parameter(torch.randn(H, D, E) / math.sqrt(D))
        self.W_O = nn.Parameter(torch.randn(H, E, D) / math.sqrt(D))
        mask = torch.tril(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)
        self.hook_q = HookPoint()  # (batch, pos, head, d_head)
        self.hook_k = HookPoint()
        self.hook_v = HookPoint()
        self.hook_attn_scores = HookPoint()  # (batch, head, query pos, key pos), scaled and masked
        self.hook_pattern = HookPoint()  # softmax of the scores
        self.hook_z = HookPoint()  # (batch, pos, head, d_head): pattern-weighted values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.hook_q(torch.einsum("bpd,hde->bphe", x, self.W_Q))
        k = self.hook_k(torch.einsum("bpd,hde->bphe", x, self.W_K))
        v = self.hook_v(torch.einsum("bpd,hde->bphe", x, self.W_V))
        n = x.shape[1]
        scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(self.d_head)
        scores = self.hook_attn_scores(scores.masked_fill(~self.mask[:n, :n], float("-inf")))
        pattern = self.hook_pattern(scores.softmax(dim=-1))
        z = self.hook_z(torch.einsum("bhqk,bkhe->bqhe", pattern, v))
        return torch.einsum("bqhe,hed->bqd", z, self.W_O)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        D, M = cfg.d_model, cfg.d_mlp
        self.W_in = nn.Parameter(torch.randn(D, M) / math.sqrt(D))
        self.b_in = nn.Parameter(torch.zeros(M))
        self.W_out = nn.Parameter(torch.randn(M, D) / math.sqrt(D))
        self.b_out = nn.Parameter(torch.zeros(D))
        self.act = F.relu if cfg.act_fn == "relu" else F.gelu
        self.hook_pre = HookPoint()  # (batch, pos, d_mlp), before the activation
        self.hook_post = HookPoint()  # after the activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.hook_pre(x @ self.W_in + self.b_in)
        return self.hook_post(self.act(pre)) @ self.W_out + self.b_out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.hook_resid_pre = HookPoint()
        self.ln1 = nn.LayerNorm(cfg.d_model) if cfg.normalization else nn.Identity()
        self.attn = Attention(cfg)
        self.hook_attn_out = HookPoint()
        self.hook_resid_mid = HookPoint()
        self.ln2 = nn.LayerNorm(cfg.d_model) if cfg.normalization else nn.Identity()
        self.mlp = MLP(cfg)
        self.hook_mlp_out = HookPoint()
        self.hook_resid_post = HookPoint()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hook_resid_pre(x)
        x = self.hook_resid_mid(x + self.hook_attn_out(self.attn(self.ln1(x))))
        return self.hook_resid_post(x + self.hook_mlp_out(self.mlp(self.ln2(x))))


class Transformer(nn.Module):
    """tokens (batch, pos) -> logits (batch, pos, d_vocab_out). Read the answer at pos -1."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.hook_embed = HookPoint()  # (batch, pos, d_model)
        self.hook_pos_embed = HookPoint()  # (batch, pos, d_model)
        self.W_E = nn.Parameter(torch.randn(cfg.d_vocab, D) / math.sqrt(D))
        self.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, D) / math.sqrt(D))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(D) if cfg.normalization else nn.Identity()
        self.W_U = nn.Parameter(torch.randn(D, cfg.d_vocab_out) / math.sqrt(cfg.d_vocab_out))
        self.hook_dict: Dict[str, HookPoint] = {}
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.name = name
                self.hook_dict[name] = module

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() == 1:
            tokens = tokens[None]
        batch, n = tokens.shape
        if n > self.cfg.n_ctx:
            raise ValueError(f"sequence of length {n} is longer than n_ctx = {self.cfg.n_ctx}")
        x = self.hook_embed(self.W_E[tokens]) + self.hook_pos_embed(self.W_pos[:n].expand(batch, n, -1))
        for block in self.blocks:
            x = block(x)
        return self.ln_final(x) @ self.W_U

    def last_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits at the last position only: (batch, d_vocab_out), equal to ``self(tokens)[:, -1]``.

        With one layer, nothing computed at the other positions after attention reaches the last position, so this
        computes the keys and values everywhere but the query, the MLP and the unembedding at the last position only:
        about three times less work, which is what makes training on a laptop practical. Hooks are not called. With
        more than one layer it falls back to the full forward pass.
        """
        if self.cfg.n_layers != 1:
            return self(tokens)[:, -1]
        if tokens.dim() == 1:
            tokens = tokens[None]
        batch, n = tokens.shape
        if n > self.cfg.n_ctx:
            raise ValueError(f"sequence of length {n} is longer than n_ctx = {self.cfg.n_ctx}")
        block = self.blocks[0]
        attn = block.attn
        x = self.W_E[tokens] + self.W_pos[:n]
        xn = block.ln1(x)
        k = torch.einsum("bpd,hde->bphe", xn, attn.W_K)
        v = torch.einsum("bpd,hde->bphe", xn, attn.W_V)
        q = torch.einsum("bd,hde->bhe", xn[:, -1], attn.W_Q)
        pattern = (torch.einsum("bhe,bkhe->bhk", q, k) / math.sqrt(attn.d_head)).softmax(dim=-1)
        z = torch.einsum("bhk,bkhe->bhe", pattern, v)
        mid = x[:, -1] + torch.einsum("bhe,hed->bd", z, attn.W_O)
        post = mid + block.mlp(block.ln2(mid))
        return self.ln_final(post) @ self.W_U

    @property
    def n_params(self) -> int:
        return sum(w.numel() for w in self.parameters())

    # ------------------------------------------------------------------ hooks
    def hook_names(self) -> List[str]:
        return list(self.hook_dict)

    @contextmanager
    def hooks(self, fwd_hooks: Sequence[Tuple[str, HookFn]]) -> Iterator["Transformer"]:
        """Attach hooks for the duration of a ``with`` block."""
        added: List[Tuple[HookPoint, HookFn]] = []
        try:
            for name, fn in fwd_hooks:
                if name not in self.hook_dict:
                    raise KeyError(f"no hook point named {name!r}; see model.hook_names()")
                point = self.hook_dict[name]
                point.fns.append(fn)
                added.append((point, fn))
            yield self
        finally:
            for point, fn in added:
                point.fns.remove(fn)

    def run_with_hooks(self, tokens: torch.Tensor, fwd_hooks: Sequence[Tuple[str, HookFn]]) -> torch.Tensor:
        with self.hooks(fwd_hooks):
            return self(tokens)

    def run_with_cache(self, tokens: torch.Tensor, names_filter=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Logits and a dict of (detached) activations.

        names_filter: None for every hook point, a name, a list of names, or a
        function name -> bool.
        """
        cache: Dict[str, torch.Tensor] = {}

        def store(x: torch.Tensor, hook: HookPoint) -> None:
            cache[hook.name] = x.detach()

        with self.hooks([(name, store) for name in self._select(names_filter)]):
            logits = self(tokens)
        return logits, cache

    def reset_hooks(self) -> None:
        for point in self.hook_dict.values():
            point.fns.clear()

    def _select(self, names_filter) -> List[str]:
        if names_filter is None:
            return self.hook_names()
        if callable(names_filter):
            return [name for name in self.hook_dict if names_filter(name)]
        names = [names_filter] if isinstance(names_filter, str) else list(names_filter)
        unknown = [name for name in names if name not in self.hook_dict]
        if unknown:
            raise KeyError(f"no hook point named {unknown}; see model.hook_names()")
        return names
