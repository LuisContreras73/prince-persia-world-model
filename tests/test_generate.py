import hashlib
import json

import h5py
import numpy as np
import pytest
from sdlpop_recorder import validate

from popwm.data import generate as gen

# --- Funciones puras (corren en cualquier máquina) ---------------------------------------------


def test_plan_jobs_dedupes_levels_and_fills_workers():
    jobs = gen.plan_jobs(levels=[1, 2, 3, 2], workers=8, seeds_per_level=None, seed=0, split="train")
    assert sorted({j["level"] for j in jobs}) == [1, 2, 3]
    assert len(jobs) >= 8  # revisión #2: no dejar procesos ociosos
    assert len({j["name"] for j in jobs}) == len(jobs)
    assert len({j["engine_seed"] for j in jobs}) == len(jobs)
    assert all(0 <= j["engine_seed"] < 2**31 for j in jobs)


def test_split_changes_job_names_and_seeds():
    a = gen.plan_jobs([1], 1, 1, 0, "train")[0]
    b = gen.plan_jobs([1], 1, 1, 0, "eval")[0]
    assert a["name"] != b["name"] and a["engine_seed"] != b["engine_seed"]
    assert "eval" in b["name"]


def test_plan_jobs_rejects_bad_seed():
    with pytest.raises(ValueError):
        gen.plan_jobs([1], 1, 1, 10**9, "train")
    with pytest.raises(ValueError):
        gen.plan_jobs([1], 1, 1, -1, "train")


def test_pick_profile_follows_transition_mix():
    """Revisión #4: la mezcla es de TRANSICIONES, aunque cada perfil haga episodios de largo distinto."""
    mix = {"normal": 0.3, "explorador": 0.3, "experto": 0.15, "novato": 0.15, "troll": 0.1}
    length = {"normal": 190, "explorador": 600, "experto": 15, "novato": 190, "troll": 1500}
    rng, realized = np.random.default_rng(0), {}
    for _ in range(3000):
        p = gen.pick_profile(mix, realized, rng)
        realized[p] = realized.get(p, 0) + length[p]
    total = sum(realized.values())
    for p, share in mix.items():
        assert abs(realized[p] / total - share) < 0.03, (p, realized[p] / total)


def test_parse_levels_dedupes():
    assert gen.parse_levels("1-3,2,7") == [1, 2, 3, 7]


# --- Con el motor ------------------------------------------------------------------------------


def _kw(**over):
    kw = dict(levels=[1], transitions=300, workers=1, explore_steps=150, seed=3)
    kw.update(over)
    return kw


@pytest.mark.motor
def test_resume_completes_half_done_quota(tmp_path, engine):
    gen.generate(engine, tmp_path, **_kw(transitions=300))
    first = validate(tmp_path)["steps"]
    gen.generate(engine, tmp_path, **_kw(transitions=600))
    total = validate(tmp_path)["steps"]
    assert first >= 300 and 600 <= total < 600 + 1500
    assert validate(tmp_path)["invalid"] == 0


@pytest.mark.motor
def test_jobs_produce_different_data(tmp_path, engine):
    out = gen.generate(engine, tmp_path, **_kw(transitions=400, seeds_per_level=2))
    assert len(out) == 2
    by_job = {}
    for m in (tmp_path / "manifests").glob("*.json"):
        meta = json.loads(m.read_text())
        with h5py.File(tmp_path / "episodes" / f"{m.stem}.h5") as f:
            by_job.setdefault(meta["job"], set()).add(hashlib.md5(f["actions/buttons"][:].tobytes()).hexdigest())
    a, b = by_job.values()
    assert not (a & b)


@pytest.mark.motor
def test_iteration_errors_do_not_stop_job(tmp_path, engine, monkeypatch):
    """Revisión #3: un fallo del motor en una iteración no tumba la corrida."""
    real, calls = gen.run_iteration, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("motor colgado (simulado)")
        return real(*a, **k)

    monkeypatch.setattr(gen, "run_iteration", flaky)
    out = gen.generate(engine, tmp_path, **_kw())
    assert out[0]["errors"] == 2 and out[0]["stopped"] is None and out[0]["steps"] >= 300
    assert (tmp_path / "errores").exists()


@pytest.mark.motor
def test_consecutive_errors_stop_job(tmp_path, engine, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("siempre falla")

    monkeypatch.setattr(gen, "run_iteration", broken)
    out = gen.generate(engine, tmp_path, **_kw())
    assert out[0]["stopped"] == "errores" and out[0]["steps"] == 0


@pytest.mark.motor
def test_refuses_mixing_splits(tmp_path, engine):
    """Revisión #5: entrenamiento y evaluación nunca en la misma carpeta."""
    gen.generate(engine, tmp_path, **_kw(transitions=100))
    with pytest.raises(ValueError, match="split"):
        gen.generate(engine, tmp_path, **_kw(transitions=100, split="eval"))


@pytest.mark.motor
def test_world_engine_records_world_and_world_cells(tmp_path, world_engine):
    out = gen.generate(world_engine, tmp_path, **_kw(world=True, world_cells=True))
    assert out[0]["steps"] >= 300
    arc = json.loads(next((tmp_path / "archives").glob("*.json")).read_text())
    assert all(len(c["cell"]) == 7 for c in arc["cells"])  # nivel, sala, fila, col, espada, tiene_espada, rejas
    h5 = next((tmp_path / "episodes").glob("*.h5"))
    with h5py.File(h5) as f:
        assert "meta/world_vec" in f and f["meta/world_vec"].shape[0] == f["states/rgb"].shape[0]
    assert validate(tmp_path)["invalid"] == 0


@pytest.mark.motor
def test_run_json_and_progress_log(tmp_path, engine):
    (tmp_path / "episodes").mkdir()
    (tmp_path / "episodes" / ("ab" * 16 + ".h5.partial")).write_bytes(b"roto")
    gen.generate(engine, tmp_path, **_kw(strategy="sala"))
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["quarantined"] == 1 and run["args"]["strategy"] == "sala"
    lines = [json.loads(x) for x in next((tmp_path / "progreso").glob("*.jsonl")).read_text().splitlines()]
    assert lines and {"steps", "cells", "rooms", "episodes"} <= set(lines[-1])
    assert lines[-1]["steps"] >= 300
