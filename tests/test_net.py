import pytest

torch = pytest.importorskip("torch")

from popwm.model.net import CONFIGS, WorldNet  # noqa: E402


def _inputs(cfg, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    noisy = torch.randn(B, 3, cfg.height, cfg.width, generator=g)
    ctx = torch.randn(B, cfg.ctx, 3, cfg.height, cfg.width, generator=g)
    actions = torch.randint(0, cfg.n_actions, (B, cfg.hist), generator=g)
    tau = torch.rand(B, generator=g)
    bucket = torch.randint(0, cfg.buckets, (B,), generator=g)
    return noisy, ctx, actions, tau, bucket


def test_output_shape_and_zero_init():
    cfg = CONFIGS["tiny"]
    net = WorldNet(cfg)
    out = net(*_inputs(cfg))
    assert out.shape == (2, 3, 200, 320)
    assert torch.count_nonzero(out) == 0


def _randomize_zero_inits(net):
    torch.manual_seed(1)
    for name, p in net.named_parameters():
        if torch.count_nonzero(p) == 0 and p.dim() >= 1:
            torch.nn.init.normal_(p, std=0.02)


def test_conditioning_is_wired():
    cfg = CONFIGS["tiny"]
    net = WorldNet(cfg).eval()
    _randomize_zero_inits(net)
    noisy, ctx, actions, tau, bucket = _inputs(cfg)
    base = net(noisy, ctx, actions, tau, bucket)
    variants = {
        "actions": (noisy, ctx, (actions + 1) % cfg.n_actions, tau, bucket),
        "tau": (noisy, ctx, actions, (tau + 0.5) % 1, bucket),
        "bucket": (noisy, ctx, actions, tau, (bucket + 1) % cfg.buckets),
        "ctx": (noisy, ctx + 1, actions, tau, bucket),
    }
    for name, args in variants.items():
        assert (net(*args) - base).abs().max() > 1e-4, name


def test_param_count_s():
    n = sum(p.numel() for p in WorldNet(CONFIGS["s"]).parameters())
    assert 30e6 < n < 40e6, n


def test_state_zero_init_keeps_output_and_head_shape():
    from dataclasses import replace

    cfg0 = CONFIGS["tiny"]
    base = WorldNet(cfg0).eval()
    for p in base.out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    cfg = replace(cfg0, state_classes=(2, 8, 3, 25))
    net = WorldNet(cfg).eval()
    missing, unexpected = net.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing  # solo faltan los parámetros nuevos del estado
    noisy, ctx, actions, tau, bucket = _inputs(cfg0)
    ref = base(noisy, ctx, actions, tau, bucket)
    for st in (torch.tensor([[0, 0, 0, 0], [1, 7, 2, 24]]), torch.full((2, 4), -1)):
        x, logits = net(noisy, ctx, actions, tau, bucket, state=st)
        assert torch.allclose(x, ref, atol=1e-6)
        assert logits.shape == (2, 4, 25)
        assert (logits[:, 0, 2:] < -1e3).all()  # clases inexistentes enmascaradas


def test_residual_starts_as_copy():
    from dataclasses import replace

    cfg = replace(CONFIGS["tiny"], residual=True)
    net = WorldNet(cfg).eval()
    noisy, ctx, actions, tau, bucket = _inputs(cfg)
    assert torch.equal(net(noisy, ctx, actions, tau, bucket), ctx[:, -1])


# --- Canal del príncipe: máscara de su caja como canal extra de entrada -------------------------------


def test_kid_channel_input_and_identity_from_plain_net():
    """Con kid_channel la entrada tiene un canal más; cargada desde una red sin canal (pesos nuevos en cero),
    la salida es idéntica con cualquier máscara."""
    from dataclasses import replace

    from popwm.train.train import widen_embed

    cfg0 = CONFIGS["tiny"]
    base = WorldNet(cfg0).eval()
    _randomize_zero_inits(base)
    cfg = replace(cfg0, kid_channel=True)
    net = WorldNet(cfg).eval()
    assert net.embed.in_channels == 3 * (1 + cfg.ctx) + 1
    net.load_state_dict(widen_embed(base.state_dict(), net.state_dict()))
    noisy, ctx, actions, tau, bucket = _inputs(cfg0)
    ref = base(noisy, ctx, actions, tau, bucket)
    mask = (torch.rand(2, 1, 200, 320) > 0.5).float()
    for m in (None, torch.zeros(2, 1, 200, 320), mask):
        assert torch.allclose(net(noisy, ctx, actions, tau, bucket, kid_mask=m), ref, atol=1e-6)
    with torch.no_grad():
        net.embed.weight[:, -1].normal_(std=0.5)
    assert (net(noisy, ctx, actions, tau, bucket, kid_mask=mask) - ref).abs().max() > 1e-4  # el canal está cableado
