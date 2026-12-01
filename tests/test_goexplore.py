import json
import shutil
from collections import namedtuple

import numpy as np
import pytest
from sdlpop_recorder import Game, validate

from popwm.actions import State
from popwm.agents.cells import cell_of
from popwm.agents.goexplore import Archive, run_iteration
from popwm.agents.profiles import PROFILES
from popwm.data import generate as gen

A, B = (1, 1, 0, 0, 0), (1, 2, 1, 3, 0)


def test_archive_keeps_shortest_prefix():
    arc = Archive()
    assert arc.add(A, np.array([1, 2, 3], np.uint8))
    assert not arc.add(A, np.array([1, 2, 3, 4], np.uint8))
    assert arc.add(A, np.array([9], np.uint8))
    assert arc.prefix(A).tolist() == [9]
    assert arc.cells == {A}


def test_choose_prefers_rare_cells():
    arc = Archive()
    arc.add(A, np.zeros(1, np.uint8))
    arc.add(B, np.zeros(2, np.uint8))
    arc.entries[A]["chosen"] = 10_000
    rng = np.random.default_rng(0)
    picks = [arc.choose(rng)[0] for _ in range(100)]
    assert picks.count(B) > 80


def test_room_strategy_favors_rooms_with_few_cells():
    """Estrategia 'sala': una sala nueva con 1 celda compite de igual a igual con una sala de 60 celdas."""
    arc = Archive()
    for col in range(10):
        for row in range(3):
            for sword in (0, 1):
                arc.add((1, 1, row, col, sword), np.zeros(1, np.uint8))  # sala 1: 60 celdas
    arc.add((1, 7, 1, 4, 0), np.zeros(1, np.uint8))  # sala 7: recién descubierta
    rng = np.random.default_rng(0)
    by_room = [arc.choose(rng, strategy="sala")[0][1] for _ in range(200)]
    by_cell = [Archive.load_dict(arc.to_dict()).choose(np.random.default_rng(0), strategy="celda")[0][1] for _ in range(1)]
    assert by_room.count(7) > 60  # ~mitad; con 'celda' sería ~1/61
    assert by_cell  # la estrategia 'celda' sigue disponible
    with pytest.raises(ValueError):
        arc.choose(rng, strategy="otra")


def test_cells_that_keep_dying_fast_are_chosen_less():
    """Experimento 30-11: la estrategia 'sala' perdió por elegir salas mortales (guardia, pinchos, caída)."""
    arc = Archive()
    arc.add(A, np.zeros(1, np.uint8))
    arc.add(B, np.zeros(1, np.uint8))
    for _ in range(20):
        arc.entries[A]["chosen"] += 1
        arc.record(A, steps=10, end_reason="death", new_cells=0)  # A: muere enseguida siempre
        arc.entries[B]["chosen"] += 1
        arc.record(B, steps=300, end_reason="step_limit", new_cells=1)
    snapshot = arc.to_dict()  # choose() cuenta la elección: se mide una elección desde el mismo estado
    picks = [Archive.load_dict(snapshot).choose(np.random.default_rng(i))[0] for i in range(200)]
    assert picks.count(B) > 150  # esperado ≈ 1/1,2 ≈ 83 %


def test_archive_roundtrip_keeps_outcomes_and_reads_old_files(tmp_path):
    arc = Archive()
    arc.add(A, np.zeros(1, np.uint8))
    arc.record(A, steps=5, end_reason="death", new_cells=2)
    back = Archive.load_dict(arc.to_dict())
    assert back.entries[A]["quick_deaths"] == 1 and back.entries[A]["found"] == 2
    old = {"version": 1, "cells": [{"cell": list(A), "prefix": "00", "chosen": 3}]}  # formato anterior
    assert Archive.load_dict(old).entries[A]["quick_deaths"] == 0


def test_room_strategy_groups_by_sword_with_world_cells():
    """Dataset v1: con espada nunca se volvió a una sala con guardia. Con celdas de mundo, 'sala' agrupa por
    (nivel, sala, tiene_espada): «sala 7 con espada» (1 celda) compite igual que «sala 7 sin espada» (60)."""
    arc = Archive()
    for col in range(10):
        for row in range(3):
            for drawn in (0, 1):
                arc.add((1, 7, row, col, drawn, 0, 0), np.zeros(1, np.uint8))  # sala 7 sin espada: 60 celdas
    arc.add((1, 7, 0, 9, 0, 1, 0), np.zeros(1, np.uint8))  # sala 7 CON espada: 1 celda
    snapshot = arc.to_dict()
    picks = [Archive.load_dict(snapshot).choose(np.random.default_rng(i), strategy="sala")[0] for i in range(200)]
    assert sum(1 for c in picks if c[5] == 1) > 70  # ~50 %; agrupando solo por sala sería ~1/61


def test_goal_bonus_pulls_armed_cells_toward_guards():
    """Experimento E: con espada nunca se volvió a los guardias. El bono dirige la exploración armada hacia ellos."""
    from popwm.agents.goexplore import guard_goal_bonus

    links = {1: (0, 2, 0, 0), 2: (1, 3, 0, 0), 3: (2, 0, 0, 0)}  # 1 - 2 - 3 en fila; guardia en la sala 3
    bonus = guard_goal_bonus(links, guard_rooms={3})
    far_armed, near_armed, near_unarmed = (1, 1, 1, 0, 0, 1, 0), (1, 3, 1, 0, 0, 1, 0), (1, 3, 1, 0, 0, 0, 0)
    assert bonus(near_armed) > bonus(far_armed) > 1.0
    assert bonus(near_unarmed) == 1.0  # sin espada no se empuja hacia el guardia
    assert bonus((1, 3, 1, 0, 0)) == 1.0  # celdas sin mundo: sin bono
    arc = Archive()
    arc.add(far_armed, np.zeros(1, np.uint8))
    arc.add(near_armed, np.zeros(1, np.uint8))
    snap = arc.to_dict()
    picks = [Archive.load_dict(snap).choose(np.random.default_rng(i), bonus=bonus)[0] for i in range(200)]
    assert picks.count(near_armed) > 150


def test_archive_roundtrip(tmp_path):
    arc = Archive()
    arc.add(A, np.array([0, 17, 255], np.uint8))
    arc.add(B, np.zeros(0, np.uint8))
    arc.entries[B]["chosen"] = 3
    path = tmp_path / "a.json"
    arc.save(path)
    back = Archive.load(path)
    assert back.cells == {A, B}
    assert back.prefix(A).tolist() == [0, 17, 255] and back.entries[B]["chosen"] == 3


def _initial_archive(engine, level=1, seed=42):
    arc = Archive()
    with Game(engine, level, seed) as game:
        arc.add(cell_of(State.from_frame(game.frame)), np.zeros(0, np.uint8))
    return arc


@pytest.mark.motor
def test_iteration_discovers_cells(tmp_path, engine):
    arc = _initial_archive(engine)
    rng = np.random.default_rng(0)
    total_new = 0
    for _ in range(3):
        out = run_iteration(engine, tmp_path, "prueba", 1, 42, arc, PROFILES["explorador"], rng, explore_steps=150)
        assert out["steps"] >= 1
        total_new += out["new_cells"]
    assert total_new > 0 and len(arc.cells) == 1 + total_new
    assert validate(tmp_path)["invalid"] == 0


@pytest.mark.motor
def test_iteration_metadata_has_profile_and_split(tmp_path, engine):
    arc = _initial_archive(engine)
    run_iteration(engine, tmp_path, "prueba", 1, 42, arc, PROFILES["troll"], np.random.default_rng(1),
                  explore_steps=40, extra={"split": "eval"})
    meta = json.loads(next((tmp_path / "manifests").glob("*.json")).read_text())
    assert meta["profile"] == "troll" and meta["split"] == "eval" and meta["prefix_steps"] == 0


@pytest.mark.motor
def test_resume_ignores_partial(tmp_path, engine):
    (tmp_path / "episodes").mkdir(parents=True)
    (tmp_path / "episodes" / ("deadbeef" * 4 + ".h5.partial")).write_bytes(b"roto")
    first = gen.generate(engine, tmp_path, levels=[1], transitions=300, workers=1, explore_steps=150, seed=3)
    assert sum(s["steps"] for s in first) >= 300
    assert validate(tmp_path)["invalid"] == 0
    assert list((tmp_path / "rotos").glob("*.partial"))
    n_before = len(list((tmp_path / "manifests").glob("*.json")))
    again = gen.generate(engine, tmp_path, levels=[1], transitions=300, workers=1, explore_steps=150, seed=3)
    assert sum(s["steps"] for s in again) == 0
    assert len(list((tmp_path / "manifests").glob("*.json"))) == n_before


@pytest.mark.motor
def test_stops_when_disk_low(tmp_path, engine, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(gen.shutil, "disk_usage", lambda _p: Usage(10**12, 10**12, 0))
    out = gen.generate(engine, tmp_path, levels=[1], transitions=300, workers=1, explore_steps=150, min_free_gb=5)
    assert out[0]["stopped"] == "disco" and out[0]["steps"] == 0
    assert not list(tmp_path.rglob("*.h5"))


def test_parse_mix_and_levels():
    assert gen.parse_levels("1-3,7") == [1, 2, 3, 7]
    mix = gen.parse_mix("novato=1,troll=3")
    assert mix == {"novato": 0.25, "troll": 0.75}
    with pytest.raises(ValueError):
        gen.parse_mix("inexistente=1")
    assert shutil is not None
