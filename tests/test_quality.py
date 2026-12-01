import h5py
import numpy as np
import pytest

from popwm.data import generate as gen
from popwm.data.quality import alerts_from, contact_sheet, quality_report
from popwm.data.recorder import PrefixRecorder


def _base_report(**over):
    report = {
        "validate": {"invalid": 0, "valid": 3},
        "replay": {"checked": 2, "identical": 2},
        "coverage": {"1": {"visited": 20, "reachable": 21, "ratio": 20 / 21}},
        "actions": {"idle_fraction": 0.05, "counts": [5] * 18},
        "images": {"black_fraction": 0.0},
    }
    report.update(over)
    return report


def test_idle_fraction_excludes_dying_steps():
    """La cola de muerte (sin teclas mientras muere) no es «quietud» del jugador."""
    from popwm.data.quality import idle_fractions

    buttons = np.zeros((10, 5), np.uint8)
    buttons[:4, 1] = 1  # 4 pasos con tecla, 6 sin
    aux = np.zeros((11, 8), np.int16)
    aux[:, 5] = 3
    aux[6:, 5] = 0  # desde el cuadro 6 está muerto (vida 0): los pasos 6..9 son la cola
    total, alive = idle_fractions(buttons, aux)
    assert total == 0.6 and abs(alive - 2 / 6) < 1e-9


def test_alerts_clean_report_has_none():
    assert alerts_from(_base_report(), coverage_levels={"1"}) == []


def test_alerts_thresholds():
    bad = _base_report(validate={"invalid": 2, "valid": 1}, replay={"checked": 4, "identical": 3},
                       actions={"idle_fraction": 0.4, "counts": [0] + [5] * 17}, images={"black_fraction": 0.05},
                       coverage={"1": {"visited": 5, "reachable": 21, "ratio": 5 / 21}})
    text = " ".join(alerts_from(bad, coverage_levels={"1"}))
    for word in ("validate", "re-simulación", "quietud", "acción", "negros", "cobertura"):
        assert word in text, word


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, engine):
    root = tmp_path_factory.mktemp("datos")
    gen.generate(engine, root, levels=[1, 3], transitions=800, workers=2, explore_steps=200, seed=11)
    return root


@pytest.mark.motor
def test_report_on_generated_dataset(dataset, engine):
    rep = quality_report(dataset, engine, replay_sample=3)
    assert rep["validate"]["invalid"] == 0
    assert rep["replay"]["checked"] == 3 and rep["replay"]["identical"] == 3
    assert rep["totals"]["steps"] >= 800
    assert set(rep["totals"]["by_level"]) == {"1", "3"}
    assert not [a for a in rep["alerts"] if "validate" in a or "re-simulación" in a]


@pytest.mark.motor
def test_replay_check_level_with_guards(dataset, engine):
    rep = quality_report(dataset, engine, replay_sample=100)  # todos, incluido el nivel 3 (esqueleto)
    assert rep["replay"]["identical"] == rep["replay"]["checked"] > 0


@pytest.mark.motor
def test_replay_check_detects_tampering(tmp_path, engine):
    gen.generate(engine, tmp_path, levels=[1], transitions=200, workers=1, explore_steps=200, seed=5)
    path = next((tmp_path / "episodes").glob("*.h5"))
    with h5py.File(path, "r+") as f:
        f["states/rgb"][3, 100, 100] = (255 - f["states/rgb"][3, 100, 100])
    rep = quality_report(tmp_path, engine, replay_sample=10)
    assert rep["replay"]["identical"] < rep["replay"]["checked"]
    assert any("re-simulación" in a for a in rep["alerts"])


@pytest.mark.motor
def test_alert_on_idle_heavy_dataset(tmp_path, engine):
    with PrefixRecorder(tmp_path, "quieto", engine=engine, level=1, seed=1, max_steps=120) as rec:
        while rec.end_reason is None:
            rec.step(())
    rep = quality_report(tmp_path, engine)
    assert rep["actions"]["idle_fraction"] == 1.0
    assert any("quietud" in a for a in rep["alerts"])


@pytest.mark.motor
def test_alert_on_generator_errors(tmp_path, engine):
    """Lección del 30-11: la tolerancia a errores del generador ocultó un AttributeError; la calidad debe avisar."""
    with PrefixRecorder(tmp_path, "g", engine=engine, level=1, seed=1, max_steps=20) as rec:
        while rec.end_reason is None:
            rec.step(("right",))
    (tmp_path / "errores").mkdir()
    (tmp_path / "errores" / "train_L01.log").write_text("Traceback (most recent call last):\n  x\nTraceback (most recent call last):\n  y\n")
    rep = quality_report(tmp_path, engine)
    assert rep["generator_errors"] == 2
    assert any("errores del generador" in a for a in rep["alerts"])


@pytest.mark.motor
def test_contact_sheet(dataset, tmp_path):
    from PIL import Image

    out = contact_sheet(dataset, tmp_path / "hoja.png", n=8, seed=0)
    img = Image.open(out)
    assert img.size == (4 * 320, 2 * 200)
    assert np.asarray(img).std() > 0
