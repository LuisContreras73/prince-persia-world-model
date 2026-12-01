import json

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from popwm.data import generate as gen  # noqa: E402
from popwm.data.visual import episode_gif, level_map, room_visits  # noqa: E402
from popwm.game.level import Level  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory, engine):
    root = tmp_path_factory.mktemp("vis")
    gen.generate(engine, root, levels=[1], transitions=400, workers=1, explore_steps=200, seed=2)
    return root


@pytest.mark.motor
def test_episode_gif_has_frames_and_scale(small, tmp_path):
    h5 = next((small / "episodes").glob("*.h5"))
    out = episode_gif(h5, tmp_path / "e.gif", count=30, scale=2)
    img = Image.open(out)
    assert img.size == (640, 400)
    assert img.n_frames == 31


@pytest.mark.motor
def test_room_visits_counts_every_frame(small):
    visits = room_visits(small)
    frames = sum(json.loads(m.read_text())["steps"] + 1 for m in (small / "manifests").glob("*.json"))
    assert sum(visits.get(1, {}).values()) == frames  # solo nivel 1
    assert all(room >= 1 for room in visits[1])


@pytest.mark.motor
def test_level_map_draws_reachable_rooms(small, engine, tmp_path):
    from popwm.agents.cells import level_file

    level = Level.from_bytes(level_file(engine, 1).read_bytes())
    out = level_map(level, room_visits(small)[1], tmp_path / "mapa.png", title="prueba")
    xs, ys = zip(*level.layout().values())
    img = Image.open(out)
    assert img.size[0] >= (max(xs) - min(xs) + 1) * 100
    assert img.size[1] >= (max(ys) - min(ys) + 1) * 60
