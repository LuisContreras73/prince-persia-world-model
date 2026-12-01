import pytest

torch = pytest.importorskip("torch")

from popwm.model.flow import (CAER_LAMBDA, HUD_WEIGHT, flow_loss, pixel_weights, sample, to_float,  # noqa: E402
                              to_uint8)
from popwm.model.net import CONFIGS, WorldNet  # noqa: E402


def test_roundtrip_uint8():
    u = torch.randint(0, 256, (2, 200, 320, 3), dtype=torch.uint8)
    x = to_float(u)
    assert x.shape == (2, 3, 200, 320) and x.min() >= -1 and x.max() <= 1
    assert torch.equal(to_uint8(x), u)


def test_pixel_weights():
    prev = torch.zeros(1, 3, 200, 320)
    w = pixel_weights(prev, prev.clone())
    assert w.shape == (1, 1, 200, 320)
    assert torch.all(w[..., :192, :] == 1) and torch.all(w[..., 192:, :] == HUD_WEIGHT)
    target = prev.clone()
    target[0, 1, 100, 160] = 0.5
    w = pixel_weights(prev, target)
    assert torch.all(w[0, 0, 99:102, 159:162] == 1 + CAER_LAMBDA)
    assert w[0, 0, 100, 163] == 1


def test_pixel_weights_kid_box():
    from popwm.model.flow import KID_WEIGHT

    prev = torch.zeros(2, 3, 200, 320)
    target = prev.clone()
    target[0, 0, 20, 30] = 0.5  # un píxel que cambia dentro de la caja de la muestra 0
    box = torch.tensor([[10, 74, 20, 68], [150, 200, 300, 320]], dtype=torch.int16)
    w = pixel_weights(prev, target, kid_box=box)
    base = pixel_weights(prev, target)
    inside = torch.zeros_like(w, dtype=torch.bool)
    inside[0, :, 10:74, 20:68] = True
    inside[1, :, 150:200, 300:320] = True
    assert torch.equal(w[inside], KID_WEIGHT * base[inside]) and torch.equal(w[~inside], base[~inside])
    assert w[0, 0, 20, 30] == (1 + CAER_LAMBDA) * KID_WEIGHT
    assert w[1, 0, 195, 310] == HUD_WEIGHT * KID_WEIGHT  # la caja puede pisar el HUD: los pesos se multiplican
    empty = torch.zeros(2, 4, dtype=torch.int16)  # caja vacía (príncipe fuera de cuadro): nada cambia
    assert torch.equal(pixel_weights(prev, target, kid_box=empty), base)


class _Zero(torch.nn.Module):
    """Red falsa que siempre predice cero: la pérdida depende solo de los pesos y del objetivo."""

    def forward(self, noisy, ctx, actions, tau, bucket):
        return torch.zeros_like(noisy)


def test_flow_loss_uses_kid_box():
    batch = _batch()
    plain, _ = flow_loss(_Zero(), batch, gen=torch.Generator().manual_seed(0))
    empty, _ = flow_loss(_Zero(), dict(batch, kid_box=torch.zeros(4, 4, dtype=torch.int16)),
                         gen=torch.Generator().manual_seed(0))
    boxed, _ = flow_loss(_Zero(), dict(batch, kid_box=torch.tensor([[0, 64, 0, 48]] * 4, dtype=torch.int16)),
                         gen=torch.Generator().manual_seed(0))
    assert torch.equal(plain, empty) and not torch.allclose(plain, boxed)


class _Oracle(torch.nn.Module):
    """Red falsa que siempre predice el objetivo verdadero."""

    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, noisy, ctx, actions, tau, bucket):
        return self.target.expand_as(noisy)


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_perfect_predictor_sampling(steps):
    target = torch.rand(1, 3, 200, 320) * 2 - 1
    ctx = torch.zeros(1, 4, 3, 200, 320)
    out = sample(_Oracle(target), ctx, torch.zeros(1, 8, dtype=torch.long), steps=steps,
                 gen=torch.Generator().manual_seed(0))
    assert torch.allclose(out, target, atol=1e-5)


def _batch(seed=0, B=4):
    # Colores lisos por cuadro: aprendible por la red tiny (64 dims por parche de 8×8×3 = 192 valores).
    g = torch.Generator().manual_seed(seed)
    colors = torch.randint(0, 256, (B, 4, 1, 1, 3), dtype=torch.uint8, generator=g)
    ctx = colors.expand(B, 4, 200, 320, 3).clone()
    target = ctx[:, -1].clone()
    target[:, 50:80, 100:140] = 255  # algo que cambia respecto del último cuadro de contexto
    return {"ctx": ctx, "target": target, "actions": torch.randint(0, 18, (B, 8), generator=g)}


def test_loss_decreases_on_fixed_batch():
    torch.manual_seed(0)
    net = WorldNet(CONFIGS["tiny"])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    batch = _batch()
    first = None
    for i in range(60):
        loss, stats = flow_loss(net, batch, gen=torch.Generator().manual_seed(i))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = stats["mse_cuadro"] if first is None else first
    assert stats["mse_cuadro"] < 0.5 * first, (first, stats["mse_cuadro"])


def test_sample_deterministic():
    torch.manual_seed(0)
    net = WorldNet(CONFIGS["tiny"]).eval()
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    ctx = torch.rand(2, 4, 3, 200, 320) * 2 - 1
    acts = torch.zeros(2, 8, dtype=torch.long)
    a = sample(net, ctx, acts, steps=2, gen=torch.Generator().manual_seed(3))
    b = sample(net, ctx, acts, steps=2, gen=torch.Generator().manual_seed(3))
    assert torch.equal(a, b) and a.min() >= -1 and a.max() <= 1


def _state_net():
    from dataclasses import replace

    torch.manual_seed(0)
    return WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 3)))


def test_flow_loss_learns_state_and_ignores_unknown():
    net = _state_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    batch = _batch()
    batch["state"] = torch.tensor([[0, 1], [1, 2], [0, 0], [1, 1]])
    batch["state_next"] = torch.tensor([[1, 1], [1, 2], [0, 0], [1, 1]])  # la espada aparece en la muestra 0
    first = None
    for i in range(60):
        loss, stats = flow_loss(net, batch, gen=torch.Generator().manual_seed(i))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = stats["ce_estado"] if first is None else first
    assert stats["ce_estado"] < 0.5 * first
    unknown = dict(batch, state=torch.full((4, 2), -1), state_next=torch.full((4, 2), -1))
    loss, stats = flow_loss(net, unknown)
    assert torch.isfinite(loss) and stats["ce_estado"] == 0


def test_sample_returns_state():
    net = _state_net().eval()
    ctx = torch.rand(2, 4, 3, 200, 320) * 2 - 1
    x, s = sample(net, ctx, torch.zeros(2, 8, dtype=torch.long), steps=2, state=torch.tensor([[0, 1], [1, 2]]),
                  return_state=True, gen=torch.Generator().manual_seed(0))
    assert x.shape == (2, 3, 200, 320) and s.shape == (2, 2) and s.dtype == torch.long
    assert (s[:, 0] < 2).all() and (s[:, 1] < 3).all()


# --- Canal del príncipe ------------------------------------------------------------------------------

KID_NAMES = ("sala", "principe_x", "principe_y", "principe_dir")


def _kid_net():
    from dataclasses import replace

    torch.manual_seed(0)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(25, 256, 256, 2), kid_channel=True))
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():  # la cabeza predice sala 5, x 120, y 120, dirección 0
        net.state_out.weight.zero_()
        net.state_out.bias.zero_()
        net.state_out.bias[5], net.state_out.bias[120] = 3.0, 5.0
    return net


def _spy_masks(net):
    seen, real = [], net.forward

    def forward(*a, kid_mask=None, **kw):
        seen.append(None if kid_mask is None else kid_mask.clone())
        return real(*a, kid_mask=kid_mask, **kw)

    net.forward = forward
    return seen


def test_flow_loss_builds_kid_mask_from_box():
    from popwm.model.kid import box_mask

    net = _kid_net()
    seen = _spy_masks(net)
    box = torch.tensor([[0, 64, 0, 48]] * 4, dtype=torch.int16)
    batch = dict(_batch(), kid_box=box, state=torch.tensor([[5, 120, 120, 0]] * 4),
                 state_next=torch.tensor([[5, 121, 120, 0]] * 4))
    loss, stats = flow_loss(net, batch, gen=torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and "ce_estado" in stats
    full = box_mask(box)
    for m, f in zip(seen[0], full):  # cada muestra: la caja o, si se ocultó, ceros
        assert torch.equal(m, f) or m.sum() == 0
    loss.backward()
    loss, _ = flow_loss(net, dict(_batch(), state=batch["state"], state_next=batch["state_next"]))  # sin caja: ceros
    assert torch.isfinite(loss) and seen[-1].sum() == 0


def test_sample_uses_predicted_kid_box_after_first_step():
    from popwm.model.kid import aux_from_state, box_mask, kid_box

    net = _kid_net().eval()
    seen = _spy_masks(net)
    ctx = torch.rand(1, 4, 3, 200, 320) * 2 - 1
    init = box_mask(torch.tensor([[50, 114, 100, 148]]))
    x, s = sample(net, ctx, torch.zeros(1, 8, dtype=torch.long), steps=3, state=torch.tensor([[5, 100, 118, 1]]),
                  return_state=True, gen=torch.Generator().manual_seed(0), kid_mask_init=init, state_names=KID_NAMES)
    assert x.shape == (1, 3, 200, 320) and s.tolist() == [[5, 120, 120, 0]]
    pred = box_mask(torch.tensor([kid_box(aux_from_state(s[0].numpy(), KID_NAMES))]))
    assert pred.sum() > 0 and not torch.equal(pred, init)
    assert len(seen) == 3 and torch.equal(seen[0], init)
    assert all(torch.equal(m, pred) for m in seen[1:])
    # Sin máscara inicial ni nombres: ceros, y el muestreo funciona igual.
    seen.clear()
    x = sample(net, ctx, torch.zeros(1, 8, dtype=torch.long), steps=2, state=torch.tensor([[5, 100, 118, 1]]))
    assert x.shape == (1, 3, 200, 320) and all(m.sum() == 0 for m in seen)
