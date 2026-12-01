import hashlib

import h5py
import numpy as np
import pytest
from sdlpop_recorder import Game, validate

from popwm.actions import ACTIONS
from popwm.agents.cells import level_file
from popwm.data.recorder import PrefixRecorder
from popwm.game.level import Level
from popwm.world import TILE_BYTES, WORLD_FIELDS, World, WorldGame

LINE = "POPW 1 4 2 3 21 120 118 0 -1 15 2 2 59 700 5 " + "ab" * TILE_BYTES


def test_parse_world_line():
    w = World.parse(LINE)
    assert (w.have_sword, w.hitp_max, w.guard_hp, w.guard_room, w.guard_alive, w.rem_min) == (1, 4, 2, 21, -1, 59)
    assert w.kid_alive == 5 and w.kid_dying
    assert len(w.tiles) == TILE_BYTES == 1464
    assert w.vector().tolist()[:3] == [1, 4, 2] and len(w.vector()) == len(WORLD_FIELDS)
    with pytest.raises(ValueError):
        World.parse("POP1 1 2 3")


def test_vector_holds_unsigned_word_values():
    """Regresión 30-11: al recoger la espada el motor hace have_sword = -1 (seg006.c:1860), que en un word es
    65535. Con int16 cada episodio de RECOGER LA ESPADA chocaba y se perdía. Los campos guardhp_* también son word."""
    w = World.parse("POPW 65535 3 65535 65535 3 120 118 0 -1 15 2 2 59 700 -1 " + "00" * TILE_BYTES)
    v = w.vector()
    assert v.dtype == np.int32 and v[WORLD_FIELDS.index("have_sword")] == 65535
    assert w.has_sword and not World.parse("POPW 0 3 0 0 0 0 0 86 0 0 0 2 60 719 -1 " + "00" * TILE_BYTES).has_sword


def test_room_events_detects_potion_loose_and_sword_changes():
    """Persistencia: detectar en la sala actual que una poción/baldosa suelta/espada cambió entre dos cuadros."""
    from popwm.world import room_events

    base = bytearray(TILE_BYTES)
    base[(5 - 1) * 30 + 23] = 10  # poción en la sala 5
    base[(5 - 1) * 30 + 25] = 11  # baldosa suelta en la sala 5
    base[(15 - 1) * 30 + 22] = 22  # espada en la sala 15
    after = bytearray(base)
    after[(5 - 1) * 30 + 23] = 1   # la poción se bebió (queda piso)
    after[(5 - 1) * 30 + 25] = 0   # la baldosa cayó (vacío)
    mk = lambda t: World(0, 3, 0, 0, 0, 0, 0, 86, 0, 0, 0, 2, 60, 700, -1, bytes(t))  # noqa: E731
    assert sorted(room_events(mk(base), mk(after), 5)) == ["baldosa", "pocion"]
    assert room_events(mk(base), mk(after), 15) == []
    gone = bytearray(base)
    gone[(15 - 1) * 30 + 22] = 1
    assert room_events(mk(base), mk(gone), 15) == ["espada"]


def _md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sticky(n, seed):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        out += [ACTIONS[rng.integers(len(ACTIONS))]] * int(rng.geometric(1 / 4))
    return out[:n]


@pytest.mark.motor
def test_world_engine_frames_identical_to_professor_engine(engine, world_engine):
    """El motor con --world debe ser el MISMO juego: cuadros y estados idénticos byte a byte."""
    acts = _sticky(400, 3)
    with Game(engine, 1, 42) as a, WorldGame(world_engine, 1, 42) as b:
        assert _md5(a.frame.rgb) == _md5(b.frame.rgb) and b.frame.world is not None
        for act in acts:
            fa, fb = a.step(act), b.step(act)
            assert _md5(fa.rgb) == _md5(fb.rgb) and fa.state == fb.state and fa.dt_ticks == fb.dt_ticks
            assert fb.world is not None
            if fa.end != "playing":
                break


@pytest.mark.motor
def test_initial_world_level1(world_engine):
    level = Level.from_bytes(level_file(world_engine, 1).read_bytes())
    with WorldGame(world_engine, 1, 42) as g:
        w = g.frame.world
    assert w.have_sword == 0 and w.hitp_max == 3 and w.rem_min == 60
    assert w.tile_type(15, 22) == 22  # la espada sigue en la sala 15 (fila 2, columna 2)
    gates = [(o.room, o.row * 10 + o.col) for o in level.objects if o.kind == "reja"]
    assert len(gates) == 5
    assert all(0 <= w.modifier(r, t) <= 255 for r, t in gates)


def _dying_prefix(world_engine):
    """Secuencia determinista que mata al príncipe en el nivel 1 (semilla 42)."""
    for k in range(20):
        rng, masks = np.random.default_rng(k), []
        with Game(world_engine, 1, 42) as g:
            while len(masks) < 3000:
                a = ACTIONS[rng.integers(len(ACTIONS))]
                for _ in range(int(rng.geometric(1 / 4))):
                    from popwm.actions import mask_of

                    masks.append(mask_of(a))
                    if g.step(a).end != "playing":
                        return np.array(masks, np.uint8)
    pytest.fail("sin prefijo mortal")


@pytest.mark.motor
def test_death_tail_records_the_dying_animation(tmp_path, world_engine):
    """Auditoría, riesgo nº 1: sin cola, la muerte es 1 cuadro. Con --death-tail=40 se graba la animación."""
    from popwm.actions import action_of
    from popwm.data.quality import quality_report

    masks = _dying_prefix(world_engine)
    cut = max(0, len(masks) - 5)  # la muerte ocurre DENTRO del episodio grabado
    with PrefixRecorder(tmp_path, "m", engine=world_engine, level=1, seed=42, prefix=masks[:cut], world=True,
                        death_tail=40, extra={"death_tail": 40}) as rec:
        for m in masks[cut:]:
            rec.step(action_of(int(m)))
        while rec.end_reason is None:
            rec.step(())
    assert rec.end_reason == "death"
    with h5py.File(rec.path) as f:
        alive = f["meta/world_vec"][:, WORLD_FIELDS.index("kid_alive")]
    dying = np.flatnonzero(alive >= 0)
    assert len(dying) >= 40, len(dying)
    rep = quality_report(tmp_path, world_engine, replay_sample=1)
    assert rep["validate"]["invalid"] == 0 and rep["replay"] == {"checked": 1, "identical": 1}


@pytest.mark.motor
def test_prefix_recorder_stores_world(tmp_path, world_engine):
    with PrefixRecorder(tmp_path, "w", engine=world_engine, level=1, seed=42, max_steps=30, world=True) as rec:
        while rec.end_reason is None:
            rec.step(("right",))
    with h5py.File(rec.path) as f:
        assert f["meta/world_vec"].shape == (31, len(WORLD_FIELDS))
        assert f["meta/world_tiles"].shape == (31, TILE_BYTES)
        assert f["meta/world_vec"].attrs["columns"]
    assert validate(tmp_path)["invalid"] == 0
