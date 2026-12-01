import json

import numpy as np
import pytest

from popwm.data.export import load_logs
from popwm.eval.rollout import bench, copy_step_fn, psnr, rollout_vs_engine
from popwm.train.data import simulate

pytestmark = pytest.mark.motor


def test_psnr_cap_and_mask():
    a = np.zeros((200, 320, 3), np.uint8)
    b = a.copy()
    assert psnr(a, b) == 100
    b[0, 0] = 255
    assert psnr(a, b) < 100
    mask = np.ones((200, 320), bool)
    mask[0, 0] = False
    assert psnr(a, b, mask) == 100


def test_oracle_gets_cap(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    traj = simulate(world_engine, logs, 0)
    j = [traj.start + 4]

    def oracle(ctx, actions):
        frame = traj.frames[j[0]]
        j[0] += 1
        return frame

    res = rollout_vs_engine(oracle, world_engine, logs, 0, horizon=20)
    assert len(res["psnr"]) == min(20, len(traj.frames) - traj.start - 4)
    assert all(p == 100 for p in res["psnr"])


def test_copy_baseline_finite(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    res = rollout_vs_engine(copy_step_fn(), world_engine, logs, 0, horizon=30)
    assert min(res["psnr"]) < 100
    assert res["model"].shape[1:] == (200, 320, 3) and res["engine"].shape == res["model"].shape


def test_random_floor_mask(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    res = rollout_vs_engine(copy_step_fn(), world_engine, logs, 0, horizon=50)
    assert 0 <= float(np.mean(res["excluido"])) < 0.05


def test_bench_writes_outputs(world_registros, world_engine, tmp_path):
    torch = pytest.importorskip("torch")
    from popwm.model.net import CONFIGS, WorldNet
    from popwm.train.train import TrainConfig, save_checkpoint

    net = WorldNet(CONFIGS["tiny"])
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(ckpt, net, net, torch.optim.AdamW(net.parameters()), 0, TrainConfig(net="tiny"))
    res = bench(ckpt, world_registros[0].parent, world_engine, tmp_path / "banco", n=1, horizon=10, steps=1,
                device="cpu")
    summary = json.loads((tmp_path / "banco" / "resumen.json").read_text())
    assert {"modelo", "copia", "piso"} <= set(summary) and summary == res
    assert "estado" not in summary  # la red no tiene estado del mundo
    assert (tmp_path / "banco" / "rollout_0.gif").stat().st_size > 0


def test_rollout_zero_steps_is_empty(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    res = rollout_vs_engine(copy_step_fn(), world_engine, logs, 0, horizon=0)
    assert res["psnr"] == [] and res["model"].shape == (0, 200, 320, 3) and res["engine"].shape == (0, 200, 320, 3)


def test_pick_episodes_skips_short():
    from popwm.eval.rollout import pick_episodes
    from popwm.train.data import Pool

    logs = {"a": {"steps": np.array([3, 200, 50, 300])}, "b": {"steps": np.array([500])}}
    val = np.array([[0, 0], [0, 2], [1, 0], [0, 1], [0, 3]])
    pool = Pool(logs=logs, index=np.array([[0, 1]]), prob=np.ones(1), val=val)
    assert pick_episodes(pool, 2, 104) == [(1, 0), (0, 1)]  # en orden, saltando los cortos
    assert pick_episodes(pool, 8, 51) == [(0, 2), (1, 0), (0, 1), (0, 3)]  # 50 pasos = 51 cuadros: alcanza
    no_val = Pool(logs=logs, index=np.array([[0, 0], [0, 1]]), prob=np.ones(2) / 2, val=np.zeros((0, 2), np.int64))
    assert pick_episodes(no_val, 8, 5) == [(0, 1)]  # sin validación: usa el índice de entrenamiento


def test_state_accuracy_oracle(world_registros, world_engine):
    from popwm.model.state import extract_states, level_state_spec

    logs = load_logs(world_registros[0])
    traj = simulate(world_engine, logs, 0)
    spec = level_state_spec(world_engine, 1)
    true = extract_states(spec, traj.world, traj.tiles, traj.aux)
    j = [traj.start + 4]

    def oracle(ctx, actions):
        oracle.last_state = true[j[0]].copy()  # el estado del cuadro que devuelve
        frame = traj.frames[j[0]]
        j[0] += 1
        return frame

    def reset_state(state):
        assert np.array_equal(state, true[traj.start + 3])  # condición: el cuadro anterior al primero predicho
        oracle.last_state = np.array(state)

    oracle.reset_state = reset_state
    res = rollout_vs_engine(oracle, world_engine, logs, 0, horizon=20)
    n = len(res["psnr"])
    assert n > 0 and res["estado_acierto"] == [1.0] * n
    assert set(res["estado_por_tipo"]) == {"espada", "reja", "baldosa", "pocion", "sala"}
    assert all(v == [1.0] * n for v in res["estado_por_tipo"].values())

    def blind(ctx, actions):  # todo «desconocido»: no acierta nada
        return ctx[-1]

    blind.reset_state = lambda s: None
    blind.last_state = np.full(len(spec.names), -1)
    res = rollout_vs_engine(blind, world_engine, logs, 0, horizon=5)
    assert res["estado_acierto"] == [0.0] * len(res["psnr"])


def test_bench_state_section(world_registros, world_engine, tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.model.state import level_state_spec
    from popwm.train.train import TrainConfig, save_checkpoint

    spec = level_state_spec(world_engine, 1)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=spec.classes))
    ckpt = tmp_path / "tiny_estado.pt"
    save_checkpoint(ckpt, net, net, torch.optim.AdamW(net.parameters()), 0, TrainConfig(net="tiny"))
    res = bench(ckpt, world_registros[0].parent, world_engine, tmp_path / "banco", n=1, horizon=10, steps=1,
                device="cpu")
    summary = json.loads((tmp_path / "banco" / "resumen.json").read_text())
    assert summary == res and summary["episodios"] == 1
    est = summary["estado"]
    assert set(est["acierto"]) == {"1", "10"} and all(0 <= v <= 1 for v in est["acierto"].values())
    assert set(est["por_tipo_final"]) == {"espada", "reja", "baldosa", "pocion", "sala"}
    assert all(0 <= v <= 1 for v in est["por_tipo_final"].values())


def test_bench_state_section_with_kid_pose(world_registros, world_engine, tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.model.state import level_state_spec
    from popwm.train.train import TrainConfig, save_checkpoint

    spec = level_state_spec(world_engine, 1, kid=True)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=spec.classes))
    ckpt = tmp_path / "tiny_principe.pt"
    save_checkpoint(ckpt, net, net, torch.optim.AdamW(net.parameters()), 0, TrainConfig(net="tiny"))
    res = bench(ckpt, world_registros[0].parent, world_engine, tmp_path / "banco", n=1, horizon=10, steps=1,
                device="cpu")
    assert "estado" in res and res["episodios"] == 1


def test_bench_with_full_state(world_registros, world_engine, tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.model.state import level_state_spec
    from popwm.train.train import TrainConfig, save_checkpoint

    spec = level_state_spec(world_engine, 1, completo=True)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=spec.classes, kid_channel=True,
                           room_var=spec.names.index("sala")))
    ckpt = tmp_path / "tiny_completo.pt"
    save_checkpoint(ckpt, net, net, torch.optim.AdamW(net.parameters()), 0, TrainConfig(net="tiny"))
    res = bench(ckpt, world_registros[0].parent, world_engine, tmp_path / "banco", n=1, horizon=10, steps=2,
                device="cpu")
    assert "cruce" in res["estado"]["por_tipo_final"]
