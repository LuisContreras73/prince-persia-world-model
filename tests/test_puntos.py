import numpy as np
import pytest

from popwm.model.state import StateSpec
from popwm.world import WORLD_FIELDS


def test_pick_index_runs_and_settle():
    from popwm.play.puntos import pick_index

    ok = np.array([0, 1, 1, 1, 1, 1, 1, 0, 1, 1], bool)
    assert pick_index(ok) == 5  # primer cuadro del tramo + 4: el contexto ya está dentro de la sala
    assert pick_index(np.array([1, 1, 0], bool)) == 1  # sin salir del tramo
    ok = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1], bool)
    target = np.zeros(9, bool)
    target[5] = True
    assert pick_index(ok, target) == 8  # el primer tramo que toca el objetivo
    assert pick_index(np.array([0, 1, 1, 0, 1], bool), np.zeros(5, bool)) == 2  # sin objetivo: fin del primer tramo
    assert pick_index(np.zeros(4, bool)) is None


def _synthetic(T=40):
    names = ("espada", "guardia:3", "guardia_muerto:3", "sala", "vivo", "vida", "vida_max")
    kinds = ("espada", "guardia", "guardia_muerto", "sala", "vivo", "vida", "vida_max")
    spec = StateSpec(names, (2, 2, 2, 25, 2, 8, 8), kinds, (-1, 2, 3, -1, -1, -1, -1))
    s = np.zeros((T, 7), np.int64)
    s[:, 1], s[:, 4] = 1, 1  # guardia en su sala, príncipe vivo
    s[:, 5], s[:, 6] = 3, 3  # vida completa
    s[:10, 3] = 1  # sala de inicio
    s[10:25, 3] = 15  # sala de la espada: la recoge en el cuadro 20
    s[20:, 0] = 1
    s[25:30, 3] = 2  # sala vecina del guardia
    s[30:, 3] = 3  # sala del guardia
    vec = np.zeros((T, len(WORLD_FIELDS)), np.int32)
    vec[:, WORLD_FIELDS.index("guard_hp")] = vec[:, WORLD_FIELDS.index("guard_hp_max")] = 3
    aux = np.zeros((T, 8), np.int16)
    aux[35:, 7] = 2  # desenvaina: empieza el combate
    return spec, s, vec, aux


def test_find_points_synthetic():
    from popwm.play.puntos import find_points

    spec, s, vec, aux = _synthetic()
    assert find_points(spec, s, vec, aux, 15, {3: {2, 9}}) == {"espada": 14, "guardia": 34}
    no_room3 = s.copy()
    no_room3[30:, 3] = 4  # nunca entra a la sala del guardia: el último cuadro en la vecina
    assert find_points(spec, no_room3, vec, aux, 15, {3: {2, 9}})["guardia"] == 29
    dead = s.copy()
    dead[:, 2] = 1  # el guardia ya murió: no sirve
    assert find_points(spec, dead, vec, aux, 15, {3: {2, 9}}) == {"espada": 14}
    dying = s.copy()
    dying[:, 4] = 0
    assert find_points(spec, dying, vec, aux, 15, {3: {2, 9}}) == {}


def test_find_points_min_health():
    from popwm.play.puntos import find_points

    spec, s, vec, aux = _synthetic()
    hurt = s.copy()
    hurt[10:15, 5] = 1  # entra herido a la sala de la espada; se cura (poción) en el cuadro 15
    assert find_points(spec, hurt, vec, aux, 15, {3: {2, 9}}, min_hp=3)["espada"] == 19
    assert find_points(spec, hurt, vec, aux, 15, {3: {2, 9}}, min_hp=1)["espada"] == 14
    hurt[:, 5] = 1
    assert find_points(spec, hurt, vec, aux, 15, {3: {2, 9}}, min_hp=3) == {}
    assert find_points(spec, hurt, vec, aux, 15, {3: {2, 9}}, min_hp=1) == {"espada": 14, "guardia": 34}


def test_find_points_guard_room_only():
    from popwm.play.puntos import find_points

    spec, s, vec, aux = _synthetic()
    assert find_points(spec, s, vec, aux, 15, {3: {2, 9}}, guard_room_only=True) == {"espada": 14, "guardia": 34}
    no_room3 = s.copy()
    no_room3[30:, 3] = 4
    assert find_points(spec, no_room3, vec, aux, 15, {3: {2, 9}}, guard_room_only=True) == {"espada": 14}
    fighting = aux.copy()
    fighting[30:, 7] = 2  # desenvaina al entrar: ya no es «antes del combate»
    assert "guardia" not in find_points(spec, s, vec, fighting, 15, {3: {2, 9}}, guard_room_only=True)


def test_best_points_prefers_health_room_then_order():
    from popwm.play.puntos import RANKS, best_points

    assert RANKS[:3] == ((3, True), (3, False), (2, True))  # vida, luego dentro de la sala del guardia
    seen = []

    def results(items):
        for origin, res in items:
            seen.append(origin)
            yield origin, res

    items = [("a", {(1, False): {"guardia": 5, "espada": 7}}), ("b", {(2, False): {"guardia": 9}}),
             ("c", {(2, True): {"guardia": 3}, (2, False): {"guardia": 4}}),
             ("d", {(3, True): {"espada": 1, "guardia": 2}}), ("e", {(3, True): {"espada": 0}})]
    assert best_points(results(items)) == {"espada": ((3, True), "d", 1), "guardia": ((3, True), "d", 2)}
    assert seen == ["a", "b", "c", "d"]  # los dos en el mejor rango: no sigue buscando
    seen.clear()
    assert best_points(results(items[:3])) == {"espada": ((1, False), "a", 7), "guardia": ((2, True), "c", 3)}
    assert seen == ["a", "b", "c"]
    more_hp = [("x", {(2, True): {"guardia": 1}}), ("y", {(3, False): {"guardia": 2}}),
               ("z", {(3, False): {"guardia": 0}})]
    assert best_points(results(more_hp)) == {"guardia": ((3, False), "y", 2)}  # la vida pesa más que la sala


@pytest.mark.motor
def test_guard_neighbors_level1(world_engine):
    from popwm.agents.cells import level_file
    from popwm.game.level import Level
    from popwm.play.puntos import guard_neighbors, sword_room_of

    lv = Level.from_bytes(level_file(world_engine, 1).read_bytes())
    assert guard_neighbors(lv) == {3: {2, 9}, 21: {5, 8, 17}}
    assert sword_room_of(lv) == 15


@pytest.mark.motor
def test_point_at_matches_trajectory(world_registros, world_engine):
    from popwm.data.export import load_logs
    from popwm.model.state import extract_states, level_state_spec
    from popwm.play.puntos import point_at
    from popwm.train.data import simulate

    traj = simulate(world_engine, load_logs(world_registros[0]), 0)
    states = extract_states(level_state_spec(world_engine, 1), traj.world, traj.tiles, traj.aux)
    i = traj.start + 20
    p = point_at(traj, states, i)
    assert np.array_equal(p["frames"], traj.frames[i - 15:i + 1]) and p["frames"].dtype == np.uint8
    assert np.array_equal(p["actions"], traj.actions[i - 16:i]) and p["actions"].dtype == np.int64
    assert np.array_equal(p["state"], states[i]) and p["state"].dtype == np.int64
    p = point_at(traj, states, 2)  # al comienzo: se repite el cuadro 0 y las teclas valen 0
    assert np.array_equal(p["frames"][:14], np.repeat(traj.frames[:1], 14, axis=0))
    assert np.array_equal(p["frames"][-3:], traj.frames[:3])
    assert (p["actions"][:14] == 0).all() and np.array_equal(p["actions"][-2:], traj.actions[:2])


@pytest.mark.motor
def test_make_points_saves_found_points(engine, world_engine, world_registros, tmp_path):
    from popwm.data.export import load_logs
    from popwm.model.state import level_state_spec
    from popwm.play.puntos import make_points
    from popwm.train.data import simulate

    spec = level_state_spec(world_engine, 1)
    # Los registros chicos no llegan a la sala 15: se usa la sala de inicio como «sala de la espada».
    out = make_points(engine, world_engine, world_registros[0].parent, tmp_path / "puntos.npz", workers=2, sword_room=1)
    z = np.load(out)
    assert "espada" in z["puntos"].tolist() and tuple(z["names"].tolist()) == spec.names
    assert z["espada_frames"].shape == (16, 200, 320, 3) and z["espada_actions"].shape == (16,)
    d = dict(zip(spec.names, z["espada_state"].tolist()))
    assert d["sala"] == 1 and d["espada"] == 0 and d["vivo"] == 1
    reg, e, i = str(z["espada_registro"]), int(z["espada_episodio"]), int(z["espada_indice"])
    traj = simulate(world_engine, load_logs(world_registros[0].parent / f"{reg}.npz"), e)
    assert np.array_equal(z["espada_frames"][-1], traj.frames[i])


@pytest.mark.motor
def test_make_points_nothing_found(engine, world_engine, world_registros, tmp_path):
    from popwm.play.puntos import make_points

    with pytest.raises(RuntimeError):  # sala inexistente y sin espada en los registros chicos
        make_points(engine, world_engine, world_registros[0].parent, tmp_path / "p.npz", workers=1, sword_room=99)
    assert not (tmp_path / "p.npz").exists()
