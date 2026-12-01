"""Caja del príncipe (popwm.model.kid) y su uso opcional en el entrenamiento (--peso-principe)."""
import json
import sys

import numpy as np
import pytest

from popwm.model.kid import BOX_H, BOX_W, kid_box

# Colores propios del príncipe en el nivel 1 (paleta del calabozo): ropa crema, piel, pelo y sombras.
# Ninguno aparece en el fondo, las antorchas ni el HUD (medido el 30-11 en 171 cuadros guionados).
KID_COLORS = np.array([(120, 92, 56), (136, 84, 76), (176, 112, 96), (184, 144, 0), (216, 184, 160),
                       (220, 128, 108), (252, 252, 216), (168, 144, 124)], np.uint8)

# (aux, caja medida de los píxeles del príncipe: y0, y1, x0, x1 inclusivos), de episodios re-simulados de
# exp_C/E/F (30-11), sin guardia en la sala y con el príncipe entero a la vista.
MEASURED = [
    ((1, 15, 82, 181, -1, 1, 15, 0), (141, 181, 56, 65)),  # de pie, mira a la izquierda
    ((1, 23, 168, 118, 0, 1, 15, 0), (78, 118, 240, 249)),  # de pie, mira a la derecha
    ((1, 6, 77, 55, -1, 3, 13, 0), (16, 54, 45, 73)),  # corre a la izquierda
    ((1, 19, 120, 118, 0, 2, 12, 0), (79, 117, 108, 135)),  # corre a la derecha
    ((1, 1, 77, 118, 0, 3, 109, 0), (100, 118, 24, 42)),  # agachado
    ((1, 7, 96, 58, 0, 2, 102, 0), (24, 58, 58, 85)),  # cae
    ((1, 6, 101, 55, -1, 2, 44, 0), (24, 55, 99, 129)),  # aterriza tras un salto, piso de arriba
    ((1, 20, 57, 55, -1, 2, 147, 0), (29, 55, 0, 15)),  # borde izquierdo de la sala
    ((1, 16, 198, 181, 0, 2, 145, 0), (160, 181, 304, 319)),  # borde derecho de la sala
    ((1, 1, 120, 181, -1, 3, 15, 0), (141, 181, 143, 152)),  # guion del motor, cuadro 90
    ((1, 1, 179, 181, 0, 3, 10, 0), (143, 181, 252, 274)),  # guion del motor, cuadro 170 (corre)
]


@pytest.mark.parametrize("aux, seen", MEASURED)
def test_kid_box_contains_measured_sprite(aux, seen):
    y0, y1, x0, x1 = kid_box(np.array(aux, np.int16))
    sy0, sy1, sx0, sx1 = seen
    assert y0 <= sy0 and sy1 < y1 and x0 <= sx0 and sx1 < x1, (kid_box(aux), seen)


def test_kid_box_size_and_clipping():
    rng = np.random.default_rng(0)
    for _ in range(500):
        aux = (1, int(rng.integers(1, 25)), int(rng.integers(30, 230)), int(rng.integers(-20, 260)),
               int(rng.choice([0, -1])), 3, 15, 0)
        y0, y1, x0, x1 = kid_box(aux)
        assert 0 <= y0 <= y1 <= 200 and 0 <= x0 <= x1 <= 320, (aux, (y0, y1, x0, x1))
        assert y1 - y0 <= BOX_H and x1 - x0 <= BOX_W
    y0, y1, x0, x1 = kid_box((1, 5, 120, 118, -1, 3, 15, 0))  # en el centro de la sala: caja entera
    assert (y1 - y0, x1 - x0) == (BOX_H, BOX_W)


def test_kid_box_extends_behind_the_kid():
    """El sprite se ancla en el borde delantero y se extiende hacia la espalda."""
    left = kid_box((1, 5, 120, 118, -1, 3, 15, 0))
    right = kid_box((1, 5, 120, 118, 0, 3, 15, 0))
    assert left[2] > right[2] and left[:2] == right[:2]


def test_kid_box_empty_without_room():
    """Con sala 0 el motor no dibuja al príncipe (draw_kid): caja vacía."""
    y0, y1, x0, x1 = kid_box((1, 0, 120, 118, -1, 3, 15, 0))
    assert y0 == y1 or x0 == x1


@pytest.mark.motor
def test_kid_box_covers_kid_pixels_in_engine(engine):
    """Guion en la sala 1 del nivel 1 (sin guardias): cae, camina, corre, se agacha, salta, trepa."""
    from sdlpop_recorder import Game

    plan = [((), 20), (("right",), 25), ((), 5), (("left",), 40), ((), 5), (("left", "shift"), 10),
            (("up",), 15), ((), 10), (("down",), 10), (("right",), 30)]
    inside = total = 0
    with Game(engine, 1, 0) as g:
        frames = [g.frame]
        for keys, n in plan:
            frames += [g.step(keys) for _ in range(n)]
    for fr in frames:
        kid = np.zeros(fr.rgb.shape[:2], bool)
        kid[:192] = (fr.rgb[:192, :, None] == KID_COLORS).all(-1).any(-1)
        y0, y1, x0, x1 = kid_box(fr.state)
        n_in, n = int(kid[y0:y1, x0:x1].sum()), int(kid.sum())
        inside, total = inside + n_in, total + n
        if fr.state[6] == 15 and n:  # de pie: el sprite entero dentro
            assert n_in == n, fr.state
    assert total > 30000 and inside / total > 0.99, (inside, total)


# --- Entrenamiento: la opción solo agrega kid_box al lote ---------------------------------------------


def test_train_moves_kid_box_to_flow_loss(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import popwm.train.train as tr

    seen = []
    real = tr.flow_loss

    def spy(net, batch, *a, **kw):
        seen.append(batch.get("kid_box"))
        return real(net, batch, *a, **kw)

    monkeypatch.setattr(tr, "flow_loss", spy)

    def batches(B=2):
        rng = np.random.default_rng(0)
        while True:
            ctx = rng.integers(0, 256, (B, 4, 200, 320, 3), dtype=np.uint8)
            yield {"ctx": ctx, "target": ctx[:, -1].copy(), "actions": rng.integers(0, 18, (B, 8)),
                   "kid_box": np.array([[100, 164, 50, 98]] * B, np.int16)}

    tr.train(tr.TrainConfig(net="tiny", batch=2, warmup=2, log_every=1, max_steps=2), batches(), tmp_path, "cpu")
    assert len(seen) == 2 and all(isinstance(b, torch.Tensor) and b.shape == (2, 4) for b in seen)


def test_cli_peso_principe_only_turns_on_loader_kid(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import popwm.train.data as data
    import popwm.train.train as tr

    loader_kw, cfgs = [], []

    class FakeLoader:
        stats = {}

        def __init__(self, *a, **kw):
            loader_kw.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(data, "LiveLoader", FakeLoader)
    monkeypatch.setattr(data, "load_pool", lambda _: None)
    monkeypatch.setattr(tr, "train", lambda cfg, loader, out, device: cfgs.append(cfg) or {"paso": 0})
    for flag in ([], ["--peso-principe"]):
        monkeypatch.setattr(sys, "argv", ["train", "--registros", str(tmp_path), "--engine", str(tmp_path),
                                          "--out", str(tmp_path), "--max-minutes", "1", *flag])
        tr.main()
        assert json.loads((tmp_path / "fin.json").read_text(encoding="utf-8"))["paso"] == 0
    assert [kw.get("kid", False) for kw in loader_kw] == [False, True]
    assert cfgs[0] == cfgs[1]  # la configuración del entrenamiento no cambia
    for kw in loader_kw:
        kw.pop("kid", None), kw.pop("seed")  # la semilla del cargador depende de la hora
    assert loader_kw[0] == loader_kw[1]


# --- Canal del príncipe: máscara de la caja y caja desde un estado predicho ------------------------------


def test_box_mask():
    torch = pytest.importorskip("torch")
    from popwm.model.kid import box_mask

    m = box_mask(torch.tensor([[10, 20, 30, 40], [0, 0, 0, 0], [190, 200, 300, 320]], dtype=torch.int16))
    assert m.shape == (3, 1, 200, 320) and m.dtype == torch.float32
    assert m[0, 0, 10:20, 30:40].eq(1).all() and m[0].sum() == 100
    assert m[1].sum() == 0  # caja vacía: sin príncipe
    assert m[2].sum() == 10 * 20
    assert box_mask(torch.tensor([[0, 8, 0, 8]]), H=16, W=16).shape == (1, 1, 16, 16)


def test_aux_from_state_gives_same_box():
    from popwm.model.kid import aux_from_state

    names = ("espada", "sala", "vivo", "principe_x", "principe_y", "principe_dir", "principe_anim", "principe_espada")
    left = aux_from_state(np.array([1, 5, 1, 120, 118, 1, 15, 0]), names)  # dirección clase 1 = izquierda
    assert left.shape == (8,)
    assert kid_box(left) == kid_box((1, 5, 120, 118, -1, 3, 15, 0))
    right = aux_from_state(np.array([1, 5, 1, 120, 118, 0, 15, 0]), names)
    assert kid_box(right) == kid_box((1, 5, 120, 118, 0, 3, 15, 0))
    unknown = aux_from_state(np.array([1, 5, 1, -1, 118, 0, 15, 0]), names)  # x desconocida: sin caja
    y0, y1, x0, x1 = kid_box(unknown)
    assert y0 == y1 or x0 == x1


def test_cli_canal_principe(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import popwm.model.state as state
    import popwm.train.data as data
    import popwm.train.train as tr

    loader_kw, cfgs = [], []

    class FakeLoader:
        stats = {}

        def __init__(self, *a, **kw):
            loader_kw.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(data, "LiveLoader", FakeLoader)
    monkeypatch.setattr(data, "load_pool", lambda _: None)
    monkeypatch.setattr(state, "level_state_spec",
                        lambda engine, level, kid=False, completo=False: state.StateSpec(("sala",), (25,), ("sala",), (-1,)))
    monkeypatch.setattr(tr, "train", lambda cfg, loader, out, device: cfgs.append(cfg) or {"paso": 0})
    base = ["train", "--registros", str(tmp_path), "--engine", str(tmp_path), "--out", str(tmp_path),
            "--max-minutes", "1"]
    monkeypatch.setattr(sys, "argv", [*base, "--canal-principe"])
    with pytest.raises(SystemExit):  # necesita la pose del príncipe en el estado
        tr.main()
    monkeypatch.setattr(sys, "argv", [*base, "--estado-principe", "--canal-principe"])
    tr.main()
    assert loader_kw[-1]["kid"] is True and cfgs[-1].kid_channel is True
    assert cfgs[-1].room_var == -1 and loader_kw[-1]["prev"] is False
    monkeypatch.setattr(sys, "argv", [*base, "--completo", "--canal-principe", "--autoregresivo", "0.5"])
    tr.main()  # --completo implica la pose del príncipe
    assert cfgs[-1].room_var == 0 and cfgs[-1].self_force == 0.5 and loader_kw[-1]["prev"] is True
