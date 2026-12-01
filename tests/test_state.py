import numpy as np
import pytest

from popwm.model.state import LOOSE_FALLEN, extract_state, extract_states, level_state_spec
from popwm.world import TILE_BYTES, WORLD_FIELDS

pytestmark = pytest.mark.motor


@pytest.fixture(scope="module")
def spec(world_engine):
    return level_state_spec(world_engine, 1)


def _start(world_engine):
    from popwm.world import WorldGame

    with WorldGame(world_engine, 1, 0) as g:
        fr = g.frame
        return fr.world.vector(), np.frombuffer(fr.world.tiles, np.uint8).copy(), np.asarray(fr.state)


def test_spec_level1(spec):
    kinds = list(spec.kinds)
    assert spec.names[0] == "espada" and spec.classes[0] == 2
    assert kinds.count("reja") == 6  # 5 rejas + la puerta de salida, con su valor crudo
    assert kinds.count("baldosa") == 12 and kinds.count("pocion") == 4
    assert kinds.count("guardia") == 2 and kinds.count("guardia_muerto") == 2
    assert all(c == 256 for c, k in zip(spec.classes, kinds) if k == "reja")
    assert all(c == LOOSE_FALLEN + 1 for c, k in zip(spec.classes, kinds) if k == "baldosa")
    assert "sala" in spec.names and "vida" in spec.names
    assert len(spec.names) == len(spec.classes) == len(spec.slots)


def test_extract_initial_state(spec, world_engine):
    vec, tiles, aux = _start(world_engine)
    s = extract_state(spec, vec, tiles, aux)
    d = dict(zip(spec.names, s.tolist()))
    assert d["espada"] == 0 and d["sala"] == int(aux[1])
    assert all(v == 0 for n, v in d.items() if n.startswith(("pocion", "baldosa", "guardia_muerto")))
    assert all(v == 1 for n, k, v in zip(spec.names, spec.kinds, s.tolist()) if k == "guardia")
    assert (s >= 0).all() and (s < np.asarray(spec.classes)).all()


def test_extract_events(spec, world_engine):
    vec, tiles, aux = _start(world_engine)
    vec = vec.copy()
    vec[WORLD_FIELDS.index("have_sword")] = 65535  # el motor pone -1 en un word al recogerla
    kinds = list(spec.kinds)
    pot, lo1, gate = kinds.index("pocion"), kinds.index("baldosa"), kinds.index("reja")
    lo2 = lo1 + 1
    t = tiles.copy()
    t[spec.slots[pot]] = 0  # la poción desapareció
    t[spec.slots[lo1]] = 0  # la baldosa cayó (queda vacío)
    t[720 + spec.slots[lo2]] = 3  # la otra tiembla: contador crudo 3
    t[720 + spec.slots[gate]] = 100  # reja a medio camino: valor crudo 100
    s = extract_state(spec, vec, t, aux)
    assert s[0] == 1 and s[pot] == 1 and s[lo1] == LOOSE_FALLEN and s[lo2] == 3 and s[gate] == 100
    t[720 + spec.slots[lo2]] = 0x82  # temblor por golpe (no cae): clases propias
    assert extract_state(spec, vec, t, aux)[lo2] == 16 + 2
    assert tiles.shape == (TILE_BYTES,)


def test_extract_states_accumulates_guard_death(spec, world_engine):
    vec, tiles, aux = _start(world_engine)
    T = 6
    vecs = np.repeat(vec[None], T, 0)
    room, alive = WORLD_FIELDS.index("guard_room"), WORLD_FIELDS.index("guard_alive")
    vecs[:, room] = [3, 3, 3, 3, 2, 2]  # sale de la sala 3 en el paso 4
    vecs[:, alive] = [-1, -1, 0, 1, -1, -1]  # el guardia de la 3 muere en el paso 2
    states = extract_states(spec, vecs, np.repeat(tiles[None], T, 0), np.repeat(aux[None], T, 0))
    dead3 = list(spec.names).index("guardia_muerto:3")
    assert states[:, dead3].tolist() == [0, 0, 1, 1, 1, 1]  # sigue muerto aunque ya no se vea


def test_spec_with_kid_pose(world_engine):
    base = level_state_spec(world_engine, 1)
    spec = level_state_spec(world_engine, 1, kid=True)
    extra = list(spec.names[len(base.names):])
    assert spec.names[:len(base.names)] == base.names
    assert extra == ["principe_x", "principe_y", "principe_dir", "principe_anim", "principe_espada"]
    assert spec.classes[len(base.names):] == (256, 256, 2, 256, 3)
    vec, tiles, aux = _start(world_engine)
    s = extract_state(spec, vec, tiles, aux)
    d = dict(zip(spec.names, s.tolist()))
    assert d["principe_x"] == int(aux[2]) and d["principe_y"] == int(aux[3])
    assert d["principe_dir"] == (1 if int(aux[4]) < 0 else 0) and d["principe_anim"] == int(aux[6])
    assert d["principe_espada"] == int(aux[7])


def test_spec_completo_extends_kid_spec(world_engine, world_registros):
    from popwm.data.export import load_logs
    from popwm.model.state import spec_for
    from popwm.train.data import simulate

    kid = level_state_spec(world_engine, 1, kid=True)
    spec = level_state_spec(world_engine, 1, completo=True)
    assert spec.names[:len(kid.names)] == kid.names  # las variables viejas son un prefijo (extend_state)
    assert spec.names[len(kid.names):] == ("guardia_presente", "guardia_x", "guardia_y", "guardia_dir",
                                           "guardia_anim", "guardia_vida", "cruce")
    assert len(spec.links) == 25 and spec.links[0] == (0, 0, 0, 0)
    assert spec_for(world_engine, 1, len(spec.names)).names == spec.names
    traj = simulate(world_engine, load_logs(world_registros[0]), 0)
    s = extract_states(spec, traj.world, traj.tiles, traj.aux)
    room, cr = s[:, spec.names.index("sala")], s[:, spec.names.index("cruce")]
    changed = np.flatnonzero(room[1:] != room[:-1]) + 1
    assert (cr[changed] > 0).all() and (cr[np.setdiff1d(np.arange(len(s)), changed)] == 0).all()
    for t in changed:  # la tabla de vecinos reproduce cada cruce real
        assert spec.links[room[t - 1]][cr[t] - 1] == room[t]
