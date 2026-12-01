import hashlib

import h5py
import numpy as np
import pytest
from sdlpop_recorder import Game, SequenceDataset, validate

from popwm.actions import ACTIONS, action_of, mask_of
from popwm.data.recorder import PrefixError, PrefixRecorder

pytestmark = pytest.mark.motor
RIGHT = mask_of(("right",))


def _md5(rgb):
    return hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def _record(root, engine, prefix, n, **kw):
    with PrefixRecorder(root, "prueba", engine=engine, level=1, seed=42, prefix=prefix, **kw) as rec:
        for _ in range(n):
            rec.step(("right",))
            if rec.end_reason:
                break
    return rec


def test_episode_passes_professor_validate(tmp_path, engine):
    _record(tmp_path, engine, np.full(30, RIGHT, np.uint8), 20, extra={"profile": "normal"})
    result = validate(tmp_path)
    assert result["valid"] == 1 and result["invalid"] == 0, result["errors"]


def test_sequence_dataset_loads(tmp_path, engine):
    _record(tmp_path, engine, np.full(10, RIGHT, np.uint8), 20)
    ds = SequenceDataset(tmp_path, 8, include_state=True)
    sample = ds[0]
    assert len(ds) == 13
    assert sample["observations"]["rgb"].shape == (9, 200, 320, 3)
    assert sample["actions"]["buttons"][:, 1].all()


def test_first_frame_equals_plain_replay(tmp_path, engine):
    prefix = np.full(25, RIGHT, np.uint8)
    rec = _record(tmp_path, engine, prefix, 10)
    with h5py.File(rec.path) as f:
        stored = f["states/rgb"][:]
        assert f.attrs["prefix_steps"] == 25
        assert f["meta/prefix_masks"][:].tolist() == prefix.tolist()
    plain = []
    with Game(engine, 1, 42) as game:
        for _ in range(35):
            plain.append(_md5(game.step(("right",)).rgb))
    assert _md5(stored[0]) == plain[24]
    assert _md5(stored[5]) == plain[29]


def _dying_prefix(engine):
    """Busca de forma determinista una secuencia de acciones que mata al príncipe en el nivel 1."""
    for k in range(20):
        rng = np.random.default_rng(k)
        masks = []
        with Game(engine, 1, 42) as game:
            while len(masks) < 3000:
                a = ACTIONS[rng.integers(len(ACTIONS))]
                for _ in range(int(rng.geometric(1 / 4))):
                    masks.append(mask_of(a))
                    if game.step(a).end != "playing":
                        return np.array(masks, np.uint8)
    pytest.fail("no se encontró un prefijo mortal")


def test_prefix_that_ends_raises(tmp_path, engine):
    prefix = _dying_prefix(engine)
    with pytest.raises(PrefixError):
        with PrefixRecorder(tmp_path, "prueba", engine=engine, level=1, seed=42, prefix=prefix):
            pass
    assert not list(tmp_path.rglob("*.h5")) and not list(tmp_path.rglob("*.partial"))
    assert not list(tmp_path.rglob("*.json"))


def test_empty_episode_leaves_no_files(tmp_path, engine):
    with PrefixRecorder(tmp_path, "prueba", engine=engine, level=1, seed=42, prefix=np.zeros(5, np.uint8)):
        pass
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_step_limit_and_extra_metadata(tmp_path, engine):
    rec = _record(tmp_path, engine, np.zeros(0, np.uint8), 50, max_steps=12, extra={"profile": "troll", "split": "eval"})
    assert rec.steps == 12 and rec.end_reason == "step_limit"
    with h5py.File(rec.path) as f:
        assert f.attrs["profile"] == "troll" and f.attrs["split"] == "eval" and f.attrs["prefix_steps"] == 0
    assert validate(tmp_path)["invalid"] == 0
    assert action_of(RIGHT) == ("right",)
