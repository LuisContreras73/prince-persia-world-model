import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from popwm.model.net import CONFIGS, WorldNet  # noqa: E402
from popwm.train.train import TrainConfig, load_weights, save_checkpoint, train  # noqa: E402


def _batches(B=2, seed=0):
    rng = np.random.default_rng(seed)
    while True:
        colors = rng.integers(0, 256, (B, 4, 1, 1, 3), dtype=np.uint8)
        ctx = np.broadcast_to(colors, (B, 4, 200, 320, 3)).copy()
        yield {"ctx": ctx, "target": ctx[:, -1].copy(), "actions": rng.integers(0, 18, (B, 8)),
               "room": np.ones(B, np.int16)}


def _cfg(**kw):
    return TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, **kw)


def test_resume_continues(tmp_path):
    first = train(_cfg(max_steps=5), _batches(), tmp_path, "cpu")
    assert first == {"paso": 5, "motivo": "max_steps"}
    second = train(_cfg(max_steps=8), _batches(seed=1), tmp_path, "cpu")
    assert second["paso"] == 8
    steps = [json.loads(line)["paso"] for line in (tmp_path / "metricas.jsonl").read_text().splitlines()]
    assert steps == list(range(1, 9))
    ck = torch.load(tmp_path / "ultimo.pt", map_location="cpu", weights_only=False)
    assert ck["paso"] == 8
    diff = [(ck["net"][k] - ck["ema"][k]).abs().max().item() for k in ck["net"]]
    assert max(diff) > 0


def test_checkpoint_from_compiled_loads_plain(tmp_path):
    torch.manual_seed(0)
    net = WorldNet(CONFIGS["tiny"])
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.05)

    class Compiled(torch.nn.Module):  # imita a torch.compile: los pesos quedan bajo _orig_mod.
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    wrapped = Compiled(net)
    opt = torch.optim.AdamW(net.parameters())
    save_checkpoint(tmp_path / "c.pt", wrapped, wrapped, opt, 3, _cfg())
    plain, cfg = load_weights(tmp_path / "c.pt")
    x = (torch.zeros(1, 3, 200, 320), torch.zeros(1, 4, 3, 200, 320), torch.zeros(1, 8, dtype=torch.long),
         torch.full((1,), 0.5), torch.zeros(1, dtype=torch.long))
    assert cfg == CONFIGS["tiny"]
    assert torch.equal(plain(*x), net(*x))


def test_md5_written(tmp_path):
    train(_cfg(max_steps=2), _batches(), tmp_path, "cpu")
    pt = tmp_path / "ultimo.pt"
    assert (tmp_path / "ultimo.pt.md5").read_text().split()[0] == hashlib.md5(pt.read_bytes()).hexdigest()


def test_time_limit(tmp_path):
    res = train(_cfg(max_minutes=0.001), _batches(), tmp_path, "cpu")
    assert res["motivo"] == "max_minutes" and (tmp_path / "ultimo.pt").exists()


def test_context_length_flag(tmp_path):
    def batches(L=2, B=2):
        rng = np.random.default_rng(0)
        while True:
            ctx = rng.integers(0, 256, (B, L, 200, 320, 3), dtype=np.uint8)
            yield {"ctx": ctx, "target": ctx[:, -1].copy(), "actions": rng.integers(0, 18, (B, 3))}

    train(TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=2, L=2, K=3), batches(), tmp_path, "cpu")
    net, cfg = load_weights(tmp_path / "ultimo.pt")
    assert (cfg.ctx, cfg.hist) == (2, 3)


def test_export_weights_half_loads(tmp_path):
    from popwm.train.train import export_weights

    train(_cfg(max_steps=2), _batches(), tmp_path, "cpu")
    out = export_weights(tmp_path / "ultimo.pt", tmp_path / "modelo.pt")
    assert out.stat().st_size < 0.6 * (tmp_path / "ultimo.pt").stat().st_size
    full, _ = load_weights(tmp_path / "ultimo.pt")
    small, cfg = load_weights(out)
    assert cfg == full.cfg
    for (k, a), (_, b) in zip(full.state_dict().items(), small.state_dict().items()):
        assert b.dtype == torch.float32 and torch.allclose(a, b, atol=1e-2, rtol=1e-2), k


def _state_batches(B=2, seed=0):
    for b in _batches(B, seed):
        b["state"] = np.array([[0, 1]] * B)
        b["state_next"] = np.array([[1, 1]] * B)
        yield b


def test_train_with_state_and_residual(tmp_path):
    cfg = TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=3, state_classes=(2, 3), residual=True)
    train(cfg, _state_batches(), tmp_path, "cpu")
    rows = [json.loads(line) for line in (tmp_path / "metricas.jsonl").read_text().splitlines()]
    assert "ce_estado" in rows[-1]
    net, ncfg = load_weights(tmp_path / "ultimo.pt")
    assert ncfg.state_classes == (2, 3) and ncfg.residual


def test_init_from_previous_checkpoint(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    train(_cfg(max_steps=2), _batches(), a, "cpu")
    cfg = TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=0, state_classes=(2, 3),
                      init_from=str(a / "ultimo.pt"))
    train(cfg, _state_batches(), b, "cpu")
    src = torch.load(a / "ultimo.pt", map_location="cpu", weights_only=False)["ema"]
    dst = torch.load(b / "ultimo.pt", map_location="cpu", weights_only=False)
    assert dst["paso"] == 0
    for k, v in src.items():
        assert torch.equal(dst["net"][k], v) and torch.equal(dst["ema"][k], v), k
    assert any(k.startswith("state_") for k in dst["net"])


def test_init_from_skips_state_layers_with_other_shape(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    train(TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=1, state_classes=(2, 3)), _state_batches(),
          a, "cpu")

    def wider():
        for x in _state_batches():
            x["state"], x["state_next"] = np.array([[0, 1, 5]] * 2), np.array([[1, 1, 6]] * 2)
            yield x

    cfg = TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=0, state_classes=(2, 3, 256),
                      init_from=str(a / "ultimo.pt"))
    train(cfg, wider(), b, "cpu")
    src = torch.load(a / "ultimo.pt", map_location="cpu", weights_only=False)["ema"]
    dst = torch.load(b / "ultimo.pt", map_location="cpu", weights_only=False)["net"]
    for k, v in src.items():
        if dst[k].shape == v.shape:
            assert torch.equal(dst[k], v), k
        else:
            assert k.startswith("state_"), k
    assert dst["state_emb.weight"].shape[0] == 3 + 4 + 257


# --- Canal del príncipe -----------------------------------------------------------------------------


def test_init_from_widens_embed_for_kid_channel(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    train(TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=1, state_classes=(2, 3)), _state_batches(),
          a, "cpu")
    cfg = TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=0, state_classes=(2, 3),
                      kid_channel=True, init_from=str(a / "ultimo.pt"))
    train(cfg, _state_batches(), b, "cpu")
    src = torch.load(a / "ultimo.pt", map_location="cpu", weights_only=False)["ema"]
    dst = torch.load(b / "ultimo.pt", map_location="cpu", weights_only=False)["net"]
    w = dst["embed.weight"]
    assert w.shape[1] == src["embed.weight"].shape[1] + 1
    assert torch.equal(w[:, :-1], src["embed.weight"]) and torch.count_nonzero(w[:, -1]) == 0
    for k, v in src.items():
        if k != "embed.weight":
            assert torch.equal(dst[k], v), k
    _, ncfg = load_weights(b / "ultimo.pt")
    assert ncfg.kid_channel


def test_train_with_kid_channel(tmp_path):
    def kid_batches():
        for x in _state_batches():
            x["kid_box"] = np.array([[100, 164, 50, 98]] * 2, np.int16)
            yield x

    cfg = TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=2, state_classes=(2, 3), kid_channel=True)
    assert train(cfg, kid_batches(), tmp_path, "cpu")["paso"] == 2
