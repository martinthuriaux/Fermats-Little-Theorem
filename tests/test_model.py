import pytest
import torch

from fermat_mi.model import ModelConfig, Transformer

D_VOCAB, D_OUT, N_CTX = 17, 7, 6


def make_model(**kwargs):
    torch.manual_seed(0)
    cfg = dict(d_vocab=D_VOCAB, d_vocab_out=D_OUT, n_ctx=N_CTX, d_model=32, n_heads=4, d_mlp=64)
    cfg.update(kwargs)
    return Transformer(ModelConfig(**cfg))


def random_tokens(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, D_VOCAB, (n, N_CTX), generator=g)


def test_forward_shape():
    assert make_model()(random_tokens()).shape == (8, N_CTX, D_OUT)


def test_cache_has_every_hook_with_expected_shapes():
    model = make_model()
    _, cache = model.run_with_cache(random_tokens())
    assert set(cache) == set(model.hook_names())
    assert cache["hook_embed"].shape == (8, N_CTX, 32)
    assert cache["blocks.0.attn.hook_q"].shape == (8, N_CTX, 4, 8)
    assert cache["blocks.0.attn.hook_pattern"].shape == (8, 4, N_CTX, N_CTX)
    assert cache["blocks.0.attn.hook_z"].shape == (8, N_CTX, 4, 8)
    assert cache["blocks.0.mlp.hook_post"].shape == (8, N_CTX, 64)
    assert cache["blocks.0.hook_resid_post"].shape == (8, N_CTX, 32)


def test_attention_is_causal():
    name = "blocks.0.attn.hook_pattern"
    _, cache = make_model().run_with_cache(random_tokens(), names_filter=name)
    pattern = cache[name]
    assert torch.allclose(pattern.sum(-1), torch.ones(8, 4, N_CTX))
    assert (pattern.triu(diagonal=1) == 0).all()


def test_residual_stream_adds_up():
    model = make_model()
    logits, c = model.run_with_cache(random_tokens())
    resid = c["hook_embed"] + c["hook_pos_embed"] + c["blocks.0.hook_attn_out"] + c["blocks.0.hook_mlp_out"]
    assert torch.allclose(resid, c["blocks.0.hook_resid_post"], atol=1e-5)
    assert torch.allclose(resid @ model.W_U, logits, atol=1e-4)


def test_patching_final_residual_copies_source_logits():
    model = make_model()
    src, tgt = random_tokens(seed=1), random_tokens(seed=2)
    src_logits, src_cache = model.run_with_cache(src)
    patched = model.run_with_hooks(tgt, [("blocks.0.hook_resid_post", lambda x, hook: src_cache[hook.name])])
    assert torch.allclose(patched, src_logits, atol=1e-5)


def test_hooks_are_removed_after_use():
    model = make_model()
    x = random_tokens()
    before = model(x)
    ablated = model.run_with_hooks(x, [("blocks.0.hook_mlp_out", lambda t, hook: torch.zeros_like(t))])
    assert not torch.allclose(ablated, before)
    assert torch.allclose(model(x), before)


def test_two_layers_with_layernorm():
    model = make_model(n_layers=2, normalization=True)
    _, cache = model.run_with_cache(random_tokens())
    assert "blocks.1.attn.hook_pattern" in cache
    assert model(random_tokens()).shape == (8, N_CTX, D_OUT)


def test_unknown_hook_name_raises():
    with pytest.raises(KeyError):
        make_model().run_with_hooks(random_tokens(), [("blocks.0.hook_nope", lambda x, hook: None)])


def test_hook_returning_wrong_shape_raises():
    with pytest.raises(ValueError):
        make_model().run_with_hooks(random_tokens(), [("blocks.0.hook_mlp_out", lambda x, hook: x[:, :1])])


@pytest.mark.parametrize("normalization", [False, True])
def test_last_logits_match_the_full_forward_pass(normalization):
    model = make_model(normalization=normalization)
    tokens = random_tokens(64)
    assert torch.allclose(model.last_logits(tokens), model(tokens)[:, -1], atol=1e-5)


def test_last_logits_give_the_same_gradients():
    model = make_model()
    tokens, labels = random_tokens(64), torch.randint(0, D_OUT, (64,), generator=torch.Generator().manual_seed(1))
    params = list(model.parameters())
    full = torch.autograd.grad(torch.nn.functional.cross_entropy(model(tokens)[:, -1], labels), params)
    fast = torch.autograd.grad(torch.nn.functional.cross_entropy(model.last_logits(tokens), labels), params)
    for g1, g2 in zip(full, fast):
        assert torch.allclose(g1, g2, atol=1e-6)


def test_last_logits_with_two_layers_fall_back():
    model = make_model(n_layers=2)
    tokens = random_tokens()
    assert torch.allclose(model.last_logits(tokens), model(tokens)[:, -1])
