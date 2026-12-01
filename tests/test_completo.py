"""Estado «completo» (cruce de sala por la tabla de vecinos, pose del guardia), condición de la sala a generar
y entrenamiento con contexto propio. Sin motor: especificaciones y trayectorias armadas a mano."""
import numpy as np
import pytest

from popwm.model.state import StateSpec, extract_state, extract_states, room_fix
from popwm.world import WORLD_FIELDS

F = len(WORLD_FIELDS)
LINKS = ((0, 0, 0, 0), (0, 2, 0, 3), (1, 0, 0, 0), (0, 0, 1, 0)) + ((0, 0, 0, 0),) * 21  # 1→der 2, 1→abajo 3


def _spec(*rows):
    names, classes, kinds, slots = zip(*rows)
    return StateSpec(names, classes, kinds, slots, links=LINKS)


def _arrays(rooms, **world):
    T = len(rooms)
    vec = np.zeros((T, F), np.int64)
    for k, v in world.items():
        vec[:, WORLD_FIELDS.index(k)] = v
    aux = np.zeros((T, 8), np.int64)
    aux[:, 1] = rooms
    return vec, np.zeros((T, 1464), np.uint8), aux


def test_cruce_follows_room_links():
    spec = _spec(("sala", 25, "sala", -1), ("cruce", 5, "cruce", -1))
    vec, tiles, aux = _arrays([1, 1, 2, 2, 1, 3, 1, 5])
    s = extract_states(spec, vec, tiles, aux)
    # 1→2 derecha (2), 2→1 izquierda (1), 1→3 abajo (4), 3→1 arriba (3), 1→5 no es vecina (0)
    assert s[:, 1].tolist() == [0, 0, 2, 0, 1, 4, 3, 0]
    assert extract_state(spec, vec, tiles, aux)[:, 1].tolist() == [0] * 8  # cuadro suelto: sin cruce


def test_guard_pose_only_in_its_room():
    spec = _spec(("sala", 25, "sala", -1), ("guardia_presente", 2, "g_presente", -1),
                 ("guardia_x", 256, "g_x", WORLD_FIELDS.index("guard_x")),
                 ("guardia_dir", 2, "g_dir", WORLD_FIELDS.index("guard_dir")),
                 ("guardia_vida", 8, "g_vida", WORLD_FIELDS.index("guard_hp")))
    vec, tiles, aux = _arrays([2, 3], guard_room=3, guard_x=150, guard_dir=-1, guard_hp=9)
    s = extract_state(spec, vec, tiles, aux)
    assert s[0].tolist() == [2, 0, 0, 0, 0]  # el guardia está en otra sala: pose en 0
    assert s[1].tolist() == [3, 1, 150, 1, 7]  # dirección −1 → clase 1 (izquierda); vida recortada a 7


def test_room_fix_uses_links():
    torch = pytest.importorskip("torch")
    names = ("espada", "sala", "cruce")
    fix = room_fix(names, LINKS)
    prev = torch.tensor([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 2, 0], [0, -1, 0]])
    pred = torch.tensor([[1, 7, 2], [0, 7, 0], [0, 7, 3], [0, 9, 1], [0, 6, 2]])
    out = fix(prev, pred)
    assert out[:, 1].tolist() == [2, 1, 1, 1, 6]  # derecha→2; sin cruce: queda; arriba sin vecina: queda; sala desconocida: la de la cabeza
    assert out[:, 0].tolist() == [1, 0, 0, 0, 0] and out[:, 2].tolist() == pred[:, 2].tolist()
    assert room_fix(("espada", "sala"), LINKS) is None  # sin «cruce» no hay nada que corregir


def test_room_next_condition_starts_neutral():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet

    torch.manual_seed(0)
    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 25, 5), room_var=1))
    for p in net.out.parameters():  # salida distinta de cero para poder comparar
        torch.nn.init.normal_(p, std=0.1)
    x, ctx = torch.randn(2, 3, 200, 320), torch.randn(2, 4, 3, 200, 320)
    a, tau, b = torch.zeros(2, 8, dtype=torch.long), torch.rand(2), torch.zeros(2, dtype=torch.long)
    st = torch.tensor([[0, 1, 0], [1, 2, 0]])
    f0, _ = net(x, ctx, a, tau, b, state=st)
    f1, _ = net(x, ctx, a, tau, b, state=st, room_next=torch.tensor([3, 4]))
    assert torch.allclose(f0, f1)  # embedding en cero: al cargar un modelo previo no cambia nada
    f1.sum().backward()
    assert net.room_next_emb.weight.grad is not None


def test_sample_applies_fix_and_room_next():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model import flow
    from popwm.model.net import CONFIGS, WorldNet

    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 25, 5), room_var=1)).eval()
    seen = []
    orig = net.forward

    def spy(*a, **kw):
        seen.append(None if kw.get("room_next") is None else kw["room_next"].tolist())
        return orig(*a, **kw)

    net.forward = spy
    fix = lambda prev, pred: torch.stack([pred[:, 0], torch.full_like(pred[:, 1], 9), pred[:, 2]], 1)  # noqa: E731
    ctx, a = torch.zeros(1, 4, 3, 200, 320), torch.zeros(1, 8, dtype=torch.long)
    _, nxt = flow.sample(net, ctx, a, steps=2, state=torch.tensor([[0, 4, 0]]), return_state=True, fix_state=fix)
    assert seen == [[4], [9]]  # 1er paso: la sala actual; luego la sala predicha ya corregida
    assert nxt[0, 1].item() == 9


def test_windows_prev_fields():
    from popwm.train.data import Trajectory, windows

    T = 12
    frames = np.stack([np.full((200, 320, 3), t, np.uint8) for t in range(T)])
    aux = np.zeros((T, 8), np.int16)
    aux[:, 1], aux[:, 2], aux[:, 3] = 1, 60 + np.arange(T), 118
    traj = Trajectory(frames=frames, actions=(np.arange(T - 1) % 17 + 1).astype(np.uint8), aux=aux, world=None,
                      start=0)
    w = windows(traj, 2, 4, 3, np.random.default_rng(0), targets=np.array([9, 2]), kid=True, prev=True)
    assert w["ctx0"][0, 0, 0, 0] == 9 - 5 and w["ctx0"][1, 0, 0, 0] == 0  # cuadro t−L−1, recortado a 0
    assert w["action0"].tolist() == [traj.actions[9 - 4], 0]  # tecla t−K−1; antes del inicio, 0
    from popwm.model.kid import kid_box

    assert w["kid_box_prev"].tolist() == [list(kid_box(aux[8])), list(kid_box(aux[1]))]


def test_self_force_replaces_last_context_frame():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model import flow
    from popwm.model.net import CONFIGS, WorldNet

    net = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 25, 5), room_var=1, kid_channel=True))
    B = 4
    batch = {"ctx": torch.full((B, 4, 200, 320, 3), 200, dtype=torch.uint8),
             "ctx0": torch.zeros((B, 200, 320, 3), dtype=torch.uint8),
             "target": torch.zeros((B, 200, 320, 3), dtype=torch.uint8),
             "actions": torch.zeros((B, 8), dtype=torch.long), "action0": torch.zeros(B, dtype=torch.long),
             "state": torch.tensor([[0, 1, 0]] * B), "state_next": torch.tensor([[0, 1, 0]] * B),
             "state_prev": torch.tensor([[0, 1, 0]] * B),
             "kid_box": torch.zeros((B, 4), dtype=torch.int16), "kid_box_prev": torch.zeros((B, 4), dtype=torch.int16)}
    out = flow.self_force(net, batch, frac=0.5)
    # la red recién creada devuelve 0 (gris 127/128): las 2 primeras muestras ya no traen el 200 real
    assert (out["ctx"][:2, -1] != 200).all() and (out["ctx"][2:, -1] == 200).all()
    assert (out["ctx"][:, :-1] == 200).all() and (out["prev_true"] == 200).all()
    loss, _ = flow.flow_loss(net, out)
    assert torch.isfinite(loss)


def test_extend_state_keeps_learned_rows():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.train.train import extend_state

    old = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 256)))  # como el nivel 1: rejas de 256 clases
    torch.nn.init.normal_(old.state_emb.weight)
    new = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 256, 5, 256)))
    src = extend_state(old.state_dict(), new.state_dict())
    assert src["state_emb.weight"].shape == new.state_emb.weight.shape
    assert torch.equal(src["state_emb.weight"][:260], old.state_emb.weight)  # (2+1)+(256+1) filas aprendidas
    assert (src["state_emb.weight"][260:] == 0).all()  # variables nuevas: condición neutra
    assert torch.equal(src["state_query"][:2], old.state_query)
    new.load_state_dict(src)


def test_carry_adam_keeps_moments_with_same_shape():
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from popwm.model.net import CONFIGS, WorldNet
    from popwm.train.train import carry_adam

    old = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 256)))
    o_opt = torch.optim.AdamW(old.parameters(), lr=1e-3)
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    o_opt.step()
    new = WorldNet(replace(CONFIGS["tiny"], state_classes=(2, 256, 5), room_var=1))
    opt = torch.optim.AdamW(new.parameters(), lr=1e-3)
    n = carry_adam(opt, o_opt.state_dict(), new)
    names = [k for k, _ in new.named_parameters()]
    st = opt.state_dict()["state"]
    carried = {names[i] for i in st}
    assert n == len(carried) and "embed.weight" in carried and "state_out.weight" in carried
    assert not carried & {"state_emb.weight", "state_query", "room_next_emb.weight"}  # forma nueva: Adam de cero
    i = names.index("embed.weight")
    assert torch.equal(st[i]["exp_avg"], o_opt.state_dict()["state"][i]["exp_avg"])
