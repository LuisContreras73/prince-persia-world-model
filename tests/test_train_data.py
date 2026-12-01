import multiprocessing
import shutil

import h5py
import numpy as np
import pytest

from popwm.actions import ACTIONS, mask_of
from popwm.agents.pulse import buttons_to_masks
from popwm.data.export import load_logs
from popwm.train.data import (ACTION_INDEX, LiveLoader, Trajectory, TrajectoryMismatch, action_index, group_of,
                              load_pool, simulate, windows)

pytestmark = pytest.mark.motor


def test_action_index():
    assert len(set(ACTION_INDEX[[mask_of(a) for a in ACTIONS]].tolist())) == 18
    assert action_index(mask_of(())) == 0


@pytest.mark.parametrize("fixture", ["world_registros", "plain_registros"])
def test_simulate_matches_recorded(fixture, request, world_engine):
    npz, root = request.getfixturevalue(fixture)
    logs = load_logs(npz)
    traj = simulate(world_engine, logs, 0)
    with h5py.File(root / str(logs["rel"][0]) / "episodes" / f"{logs['episode_id'][0]}.h5") as f:
        assert np.array_equal(traj.frames[traj.start:], f["states/rgb"][:])
        masks = buttons_to_masks(f["actions/buttons"][:])
    assert np.array_equal(traj.actions[traj.start:], ACTION_INDEX[masks])
    assert (traj.world is None) == (fixture == "plain_registros")


def test_simulate_detects_mismatch(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    logs["md5"][0][0] = "0" * 32
    with pytest.raises(TrajectoryMismatch):
        simulate(world_engine, logs, 0)


def test_windows_alignment(world_registros, world_engine):
    logs = load_logs(world_registros[0])
    traj = simulate(world_engine, logs, 0)
    rng = np.random.default_rng(0)
    targets = rng.integers(traj.start + 1, len(traj.frames), 16)
    w = windows(traj, 16, 4, 8, rng, targets=targets)
    for k, j in enumerate(targets):
        assert np.array_equal(w["ctx"][k, -1], traj.frames[j - 1])
        assert np.array_equal(w["target"][k], traj.frames[j])
        assert w["actions"][k, -1] == traj.actions[j - 1]
    w = windows(traj, 64, 4, 8, rng)
    assert w["ctx"].shape == (64, 4, 200, 320, 3) and w["ctx"].dtype == np.uint8
    assert w["actions"].shape == (64, 8) and w["actions"].dtype == np.int64


def test_windows_padding_at_start():
    frames = np.stack([np.full((200, 320, 3), t, np.uint8) for t in range(10)])
    traj = Trajectory(frames=frames, actions=(np.arange(9) % 17 + 1).astype(np.uint8),
                      aux=np.zeros((10, 8), np.int16), world=None, start=0)
    w = windows(traj, 1, 4, 8, np.random.default_rng(0), targets=np.array([1]))
    assert all(np.array_equal(w["ctx"][0, i], frames[0]) for i in range(4))
    assert (w["actions"][0, :7] == 0).all() and w["actions"][0, 7] == traj.actions[0]


def _pool_dir(tmp_path, *regs):
    for npz, _ in regs:
        shutil.copy(npz, tmp_path / npz.name)
    return tmp_path


def test_group_and_split(world_registros, plain_registros, tmp_path):
    assert group_of("exp_F", "dirigido") == "dirigido" and group_of("exp_F", "control") == "natural"
    pool = load_pool(_pool_dir(tmp_path, world_registros, plain_registros))
    names = list(pool.logs)
    # validación = el job de nombre mayor en (exp_F, dirigido); piloto tiene un solo job → todo a entrenamiento
    f = pool.logs["exp_F"]
    jobs = sorted({m["job"] for m in f["manifests"]})
    assert len(jobs) >= 2
    val = {(names[d], e) for d, e in pool.val.tolist()}
    assert val == {("exp_F", e) for e, m in enumerate(f["manifests"]) if m["job"] == jobs[-1]}
    assert all(names[d] != "piloto" for d, _ in pool.val.tolist())
    # masa del grupo dirigido y peso de las muertes
    is_f = np.array([names[d] == "exp_F" for d, _ in pool.index.tolist()])
    assert abs(pool.prob[is_f].sum() - 0.2 / 0.95) < 1e-9 and abs(pool.prob.sum() - 1) < 1e-9  # sin «genetico»: se renormaliza
    for grp in (is_f, ~is_f):
        ratios = []
        for (d, e), p in zip(pool.index[grp].tolist(), pool.prob[grp].tolist()):
            m = pool.logs[names[d]]["manifests"][e]
            ratios.append(p / (int(pool.logs[names[d]]["steps"][e]) * (0.5 if m["end_reason"] == "death" else 1.0)))
        assert np.allclose(ratios, ratios[0])


def test_live_loader_safe_with_threads(world_registros, world_engine, tmp_path):
    """En el entrenamiento el proceso ya tiene hilos (torch, CUDA): fork() podría trabar a los trabajadores."""
    import threading
    import warnings

    stop = threading.Event()
    th = threading.Thread(target=stop.wait, daemon=True)  # un hilo vivo, como los de torch
    th.start()
    pool = load_pool(_pool_dir(tmp_path, world_registros))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with LiveLoader(pool, world_engine, batch=4, workers=1, windows_per_traj=8, buffer=16) as loader:
                next(iter(loader))
    finally:
        stop.set()
    assert not [w for w in caught if "fork" in str(w.message)]


def test_live_loader_prefetches_in_background(world_registros, world_engine, tmp_path):
    """Los lotes se arman en segundo plano: con lotes listos, next() no espera ingesta ni ensamblado."""
    import time

    pool = load_pool(_pool_dir(tmp_path, world_registros))
    with LiveLoader(pool, world_engine, batch=4, workers=2, windows_per_traj=8, buffer=32) as loader:
        deadline = time.time() + 60
        while loader.stats["listos"] < 3 and time.time() < deadline:
            time.sleep(0.1)
        it = iter(loader)
        t = time.perf_counter()
        next(it)
        assert time.perf_counter() - t < 0.05


def test_live_loader_assembly_is_cheap(world_registros, world_engine, tmp_path):
    """Armar un lote de 64 ventanas no debe costar más que copiar sus cuadros.

    En la A100, desempaquetar trozos de 61 MB que cruzaban la cola dejó a la GPU ~50 % del tiempo esperando.
    Con memoria compartida, el hilo solo copia el lote (≈ 61 MB) y no ingiere cuadros por la cola.
    """
    import time

    pool = load_pool(_pool_dir(tmp_path, world_registros))
    with LiveLoader(pool, world_engine, batch=64, workers=4, windows_per_traj=64, buffer=1024, seed=2) as loader:
        it = iter(loader)
        deadline = time.time() + 120
        while loader.stats["listos"] < 12 and time.time() < deadline:
            next(it)
        assert loader.stats["ms_por_lote"] < 40, loader.stats
        # requisito estructural: por la cola solo viajan índices de ranuras, nunca cuadros
        assert loader.stats["bytes_cola_por_ventana"] < 64, loader.stats


def test_live_loader_batches(world_registros, plain_registros, world_engine, tmp_path):
    pool = load_pool(_pool_dir(tmp_path, world_registros, plain_registros))
    with LiveLoader(pool, world_engine, batch=8, workers=2, windows_per_traj=16, buffer=64, seed=1) as loader:
        it = iter(loader)
        for _ in range(2):
            b = next(it)
            assert b["ctx"].shape == (8, 4, 200, 320, 3) and b["ctx"].dtype == np.uint8
            assert b["target"].shape == (8, 200, 320, 3) and b["actions"].shape == (8, 8)
    assert multiprocessing.active_children() == []


def test_windows_include_state(world_registros, plain_registros, world_engine):
    from popwm.model.state import extract_states, level_state_spec

    spec = level_state_spec(world_engine, 1)
    logs = load_logs(world_registros[0])
    traj = simulate(world_engine, logs, 0)
    assert traj.tiles is not None and traj.tiles.shape == (len(traj.frames), 1464)
    rng = np.random.default_rng(0)
    targets = rng.integers(traj.start + 1, len(traj.frames), 8)
    w = windows(traj, 8, 4, 8, rng, targets=targets, spec=spec)
    for k, j in enumerate(targets):
        assert np.array_equal(w["state"][k], extract_states(spec, traj.world, traj.tiles, traj.aux)[j - 1])
        assert np.array_equal(w["state_next"][k], extract_states(spec, traj.world, traj.tiles, traj.aux)[j])
    plain = simulate(world_engine, load_logs(plain_registros[0]), 0)
    wp = windows(plain, 4, 4, 8, rng, spec=spec)
    assert wp["state"].shape == (4, len(spec.names)) and (wp["state"] == -1).all() and (wp["state_next"] == -1).all()


def test_live_loader_with_state(world_registros, world_engine, tmp_path):
    from popwm.model.state import level_state_spec

    spec = level_state_spec(world_engine, 1)
    pool = load_pool(_pool_dir(tmp_path, world_registros))
    with LiveLoader(pool, world_engine, batch=4, workers=1, windows_per_traj=8, buffer=16, spec=spec) as loader:
        b = next(iter(loader))
    assert b["state"].shape == (4, len(spec.names)) and b["state_next"].dtype == np.int64


def test_windows_kid_box_only_on_request():
    from popwm.model.kid import kid_box

    frames = np.zeros((10, 200, 320, 3), np.uint8)
    aux = np.array([(1, 1 + t % 3, 60 + 15 * t, (55, 118, 181)[t % 3], -(t % 2), 3, 15, 0) for t in range(10)],
                   np.int16)
    traj = Trajectory(frames=frames, actions=np.zeros(9, np.uint8), aux=aux, world=None, start=0)
    targets = np.array([1, 4, 9, 9])
    assert "kid_box" not in windows(traj, 4, 4, 8, np.random.default_rng(0), targets=targets)
    w = windows(traj, 4, 4, 8, np.random.default_rng(0), targets=targets, kid=True)
    assert w["kid_box"].dtype == np.int16 and w["kid_box"].shape == (4, 4)
    assert w["kid_box"].tolist() == [list(kid_box(aux[t])) for t in targets]  # caja del cuadro OBJETIVO


def test_live_loader_with_kid_box(world_registros, world_engine, tmp_path):
    from popwm.train.data import _specs

    assert "kid_box" not in _specs(4, 8) and _specs(4, 8, kid=True)["kid_box"] == ((4,), np.dtype(np.int16))
    pool = load_pool(_pool_dir(tmp_path, world_registros))
    with LiveLoader(pool, world_engine, batch=4, workers=1, windows_per_traj=8, buffer=16, kid=True) as loader:
        b = next(iter(loader))
    assert b["kid_box"].shape == (4, 4) and b["kid_box"].dtype == np.int16
    assert ((b["kid_box"][:, 1] - b["kid_box"][:, 0]) > 0).any()


def test_group_genetico_gets_its_own_share(world_registros, plain_registros, tmp_path):
    assert group_of("genetico_rng0", "genetico") == "genetico" and group_of("genetico", ".") == "genetico"
    d = _pool_dir(tmp_path, world_registros, plain_registros)
    shutil.copy(plain_registros[0], d / "genetico_rng0.npz")
    pool = load_pool(d)
    names = list(pool.logs)
    gen = np.array([names[i].startswith("genetico") for i, _ in pool.index.tolist()])
    assert abs(pool.prob[gen].sum() - 0.05) < 1e-9 and abs(pool.prob.sum() - 1) < 1e-9


def test_windows_oversample_room_crossings():
    T = 200
    frames = np.zeros((T, 200, 320, 3), np.uint8)
    aux = np.zeros((T, 8), np.int16)
    aux[:, 1] = 1
    aux[120:, 1] = 2  # un solo cruce de sala: el cuadro 120 ya es la sala nueva
    traj = Trajectory(frames=frames, actions=np.zeros(T - 1, np.uint8), aux=aux, world=None, start=10)
    near = lambda t: (t >= 120) & (t < 120 + 4)  # noqa: E731 — el cruce y los 3 cuadros siguientes
    w = windows(traj, 8, 4, 8, np.random.default_rng(0), cruces=1.0)
    assert w["target"].shape == (8, 200, 320, 3) and (w["room"] == 2).all()  # objetivos en la sala nueva
    t_all = _targets(traj, 400, cruces=1.0)
    assert near(t_all).all()
    t_half = _targets(traj, 400, cruces=0.5)
    assert 0.4 < near(t_half).mean() < 0.65 and (t_half > traj.start).all()
    t_none = _targets(traj, 400, cruces=0.0)
    assert near(t_none).mean() < 0.1
    flat = Trajectory(frames=frames, actions=traj.actions, aux=np.ones((T, 8), np.int16), world=None, start=10)
    t_flat = _targets(flat, 50, cruces=1.0)  # sin cruces: uniforme, sin error
    assert len(t_flat) == 50 and (t_flat > flat.start).all()


def _targets(traj, n, cruces):
    from popwm.train.data import pick_targets

    return pick_targets(traj, n, np.random.default_rng(1), cruces=cruces)
