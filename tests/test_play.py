import numpy as np
import pytest

from popwm.actions import mask_of
from popwm.play.play import buttons_mask, next_deadline
from popwm.train.data import action_index


def test_buttons_union_held_and_tapped():
    km = {1: "left", 2: "right", 3: "shift"}
    assert buttons_mask(set(), {2}, km) == mask_of(("right",))  # toque corto entre dos pasos: cuenta
    assert buttons_mask({1, 2}, set(), km) == mask_of(("left",))  # izquierda gana a derecha (regla del motor)
    assert buttons_mask({3}, {9}, km) == mask_of(("shift",))  # teclas sin función se ignoran


def test_no_backlog():
    assert next_deadline(10.0, 10.5, 1 / 12) == 10.5
    assert next_deadline(10.0, 10.01, 1 / 12) == 10.0 + 1 / 12


def _session(steps=1):
    torch = pytest.importorskip("torch")
    from popwm.model.net import CONFIGS, WorldNet
    from popwm.play.play import PlaySession

    torch.manual_seed(0)
    net = WorldNet(CONFIGS["tiny"])
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    start = np.stack([np.full((200, 320, 3), 40 * k, np.uint8) for k in range(4)])
    return PlaySession(net, start, K=8, steps=steps, device="cpu"), start


def test_session_step_updates_context():
    s, _ = _session()
    m = mask_of(("right",))
    frame, ms = s.step(m)
    assert frame.shape == (200, 320, 3) and frame.dtype == np.uint8 and ms > 0
    assert np.array_equal(s.ctx[-1], frame)
    assert s.history[-1] == action_index(m) and len(s.history) == 8


def test_reset_restores_start():
    s, start = _session()
    for _ in range(3):
        s.step(0)
    s.reset()
    assert np.array_equal(s.ctx, start) and (s.history == 0).all()


@pytest.mark.motor
def test_make_start(engine, tmp_path):
    from sdlpop_recorder import Game

    from popwm.play.start import make_start

    out = make_start(engine, tmp_path / "inicio.npz")
    z = np.load(out)
    frames = z["frames"]
    assert frames.shape == (4, 200, 320, 3) and frames.dtype == np.uint8 and "state" not in z
    with Game(engine, 1, 0) as g:
        assert np.array_equal(frames[0], g.frame.rgb)


@pytest.mark.motor
def test_make_start_with_state(engine, world_engine, tmp_path):
    from popwm.model.state import level_state_spec
    from popwm.play.start import make_start
    from popwm.world import WorldGame

    spec = level_state_spec(world_engine, 1)
    z = np.load(make_start(engine, tmp_path / "inicio.npz", world_engine=world_engine))
    assert z["frames"].shape == (4, 200, 320, 3)
    assert z["state"].dtype == np.int64 and z["state"].shape == (len(spec.names),)
    assert tuple(z["state_names"].tolist()) == spec.names
    d = dict(zip(z["state_names"].tolist(), z["state"].tolist()))
    with WorldGame(world_engine, 1, 0) as g:
        room = int(g.frame.state[1])
    assert d["espada"] == 0 and d["sala"] == room and d["vivo"] == 1


def test_should_restart():
    from popwm.play.play import should_restart

    assert not should_restart(0, True)  # vivo: una tecla no reinicia
    assert not should_restart(39, True)  # todavía en la animación de muerte
    assert not should_restart(40, False)  # «Press Button to Continue» espera una tecla
    assert should_restart(40, True) and should_restart(120, True)
    assert should_restart(5, True, tail=5) and not should_restart(4, True, tail=5)


def test_effective_mask():
    from popwm.play.play import effective_mask

    m = mask_of(("right", "shift"))
    assert effective_mask(m, 0) == m  # vivo: las teclas cuentan
    assert effective_mask(m, 1) == 0 and effective_mask(m, 39) == 0  # muriendo: como los datos, sin teclas


def test_should_freeze():
    from popwm.play.play import should_freeze

    assert not should_freeze(0) and not should_freeze(39)
    assert should_freeze(40) and should_freeze(41)  # fin de la cola grabada: no hay datos después
    assert should_freeze(3, tail=3) and not should_freeze(2, tail=3)


def test_step_ignores_keys_while_dying():
    s, _ = _session()
    m = mask_of(("right",))
    s.dead_steps = 5  # la red sin estado no lo toca: queda fijo para la prueba
    s.step(m)
    assert s.history[-1] == 0
    s.dead_steps = 0
    s.step(m)
    assert s.history[-1] == action_index(m)


def _state_net(bias_class: int):
    """Red tiny con estado (espada, sala, vivo) cuya cabeza predice siempre la clase `bias_class`."""
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet

    torch.manual_seed(0)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 25, 2)))
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        net.state_out.weight.zero_()
        net.state_out.bias.zero_()
        net.state_out.bias[bias_class] = 5.0
    return net


def test_session_carries_state():
    from popwm.play.play import PlaySession

    start = np.stack([np.full((200, 320, 3), 40 * k, np.uint8) for k in range(4)])
    names = ("espada", "sala", "vivo")
    s0 = np.array([0, 1, 1], np.int64)
    s = PlaySession(_state_net(0), start, K=8, steps=1, device="cpu", start_state=s0, state_names=names)
    assert s.state.dtype == np.int64 and np.array_equal(s.state, s0) and s.dead_steps == 0
    for k in range(3):
        frame, _ = s.step(0)
        assert frame.shape == (200, 320, 3)
        assert isinstance(s.state, np.ndarray) and s.state.dtype == np.int64 and s.state.shape == (3,)
        assert np.array_equal(s.state, [0, 0, 0])  # la cabeza predice clase 0: vivo = 0 → muriendo
        assert s.dead_steps == k + 1
    s.reset()
    assert np.array_equal(s.state, s0) and s.dead_steps == 0 and np.array_equal(s.ctx, start)
    s.state[0] = 1  # la copia de la sesión no toca la condición inicial
    s.reset()
    assert np.array_equal(s.state, s0)

    alive = PlaySession(_state_net(1), start, K=8, steps=1, device="cpu", state_names=names)
    assert np.array_equal(alive.state, [-1, -1, -1])  # sin estado inicial: desconocido
    alive.step(0)
    assert np.array_equal(alive.state, [1, 1, 1]) and alive.dead_steps == 0

    blind = PlaySession(_state_net(0), start, K=8, steps=1, device="cpu")  # sin nombres: no sabe quién es «vivo»
    blind.step(0)
    assert blind.dead_steps == 0


def test_load_point_sets_context_history_state():
    from popwm.play.play import PlaySession

    start = np.stack([np.full((200, 320, 3), 40 * k, np.uint8) for k in range(4)])
    names, s0 = ("espada", "sala", "vivo"), np.array([0, 1, 1], np.int64)
    s = PlaySession(_state_net(1), start, K=8, steps=1, device="cpu", start_state=s0, state_names=names)
    frames = np.stack([np.full((200, 320, 3), k, np.uint8) for k in range(16)])
    actions, st = np.arange(16) % 18, np.array([1, 15, 1])
    s.dead_steps = 7
    s.load_point(frames, actions, st)
    assert np.array_equal(s.ctx, frames[-4:]) and np.array_equal(s.history, actions[-8:])
    assert np.array_equal(s.state, st) and np.array_equal(s.step_fn.last_state, st) and s.dead_steps == 0
    s.step(0)
    s.reset()  # F9 y la muerte vuelven al comienzo del nivel, no al punto
    assert np.array_equal(s.ctx, start) and np.array_equal(s.state, s0) and (s.history == 0).all()
    s.load_point(frames[:2], np.array([3, 4]))  # pocos cuadros y teclas: se rellena como el cargador
    assert np.array_equal(s.ctx, frames[[0, 0, 0, 1]]) and np.array_equal(s.history, [0, 0, 0, 0, 0, 0, 3, 4])
    assert np.array_equal(s.state, [-1, -1, -1])  # sin estado del punto: desconocido

    plain, _ = _session()
    plain.load_point(frames, actions, st)
    assert plain.state is None and np.array_equal(plain.ctx, frames[-4:])


def test_load_points_checks_names(tmp_path):
    from popwm.play.play import load_points

    f = np.zeros((16, 200, 320, 3), np.uint8)
    np.savez(tmp_path / "p.npz", puntos=np.array(["espada"]), names=np.array(["espada", "sala"]),
             espada_frames=f, espada_actions=np.arange(16), espada_state=np.array([0, 15]))
    pts = load_points(tmp_path / "p.npz", ["espada", "sala"])
    assert list(pts) == ["espada"] and pts["espada"][0].shape == f.shape and np.array_equal(pts["espada"][2], [0, 15])
    assert load_points(tmp_path / "p.npz", ["espada", "vida"])["espada"][2] is None  # otras variables: sin estado
    assert load_points(tmp_path / "p.npz", None)["espada"][2] is None


def test_session_without_state_has_none():
    s, _ = _session()
    s.step(0)
    assert s.state is None and s.dead_steps == 0


def test_session_pads_start_to_context():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.play.play import PlaySession

    net = WorldNet(replace(CONFIGS["tiny"], ctx=8))
    start = np.stack([np.full((200, 320, 3), 40 * k, np.uint8) for k in range(4)])
    s = PlaySession(net, start, K=8, steps=1, device="cpu")
    assert s.ctx.shape[0] == 8
    assert all(np.array_equal(s.ctx[i], start[0]) for i in range(5)) and np.array_equal(s.ctx[-1], start[-1])
    s.step(0)


def test_load_points_picks_state_matching_names(tmp_path):
    from popwm.play.play import load_points

    f = np.zeros((16, 200, 320, 3), np.uint8)
    path = tmp_path / "p.npz"
    np.savez(path, puntos=np.array(["espada"]), names=np.array(["a", "b"]), names_principe=np.array(["a", "b", "principe_x"]),
             espada_frames=f, espada_actions=np.zeros(16, np.int64), espada_state=np.array([1, 2]),
             espada_state_principe=np.array([1, 2, 77]))
    assert load_points(path, ["a", "b"])["espada"][2].tolist() == [1, 2]
    assert load_points(path, ["a", "b", "principe_x"])["espada"][2].tolist() == [1, 2, 77]
    assert load_points(path, ["otra"])["espada"][2] is None


def test_session_with_kid_channel_passes_names_and_current_box(monkeypatch):
    """Red tiny con canal del príncipe: el paso recibe los nombres del estado y la caja de la pose actual."""
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    import popwm.model.flow as flow
    from popwm.model.kid import aux_from_state, box_mask, kid_box
    from popwm.model.net import CONFIGS, WorldNet
    from popwm.play.play import PlaySession

    calls, real = [], flow.sample

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(flow, "sample", spy)
    torch.manual_seed(0)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(25, 2, 256, 256, 2), kid_channel=True))
    names = ("sala", "vivo", "principe_x", "principe_y", "principe_dir")
    s0 = np.array([5, 1, 120, 118, 1], np.int64)
    start = np.stack([np.full((200, 320, 3), 40 * k, np.uint8) for k in range(4)])
    s = PlaySession(net, start, K=8, steps=2, device="cpu", start_state=s0, state_names=names)
    frame, _ = s.step(0)
    assert frame.shape == (200, 320, 3) and s.state.shape == (5,)
    kw = calls[-1]
    assert tuple(kw["state_names"]) == names
    expected = box_mask(torch.tensor([kid_box(aux_from_state(s0, names))]))
    assert expected.sum() > 0 and torch.equal(kw["kid_mask_init"].cpu(), expected)
