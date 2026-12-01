import numpy as np
import pytest

from popwm.data import generate as gen
from popwm.data.export import export_logs, load_logs, verify_logs

pytestmark = pytest.mark.motor


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, world_engine):
    root = tmp_path_factory.mktemp("exp")
    gen.generate(world_engine, root, levels=[1], transitions=600, workers=1, explore_steps=150, seed=4,
                 world_cells=True, death_tail=40)
    return root


def test_export_roundtrip_and_regenerates_identical_frames(dataset, world_engine, tmp_path):
    out = export_logs(dataset, tmp_path / "logs.npz")
    logs = load_logs(out)
    assert len(logs["episode_id"]) == len(list((dataset / "manifests").glob("*.json")))
    assert logs["masks"].dtype == np.uint8 and logs["offsets"][-1] == len(logs["masks"])
    assert out.stat().st_size < 200_000  # unos pocos KB frente a ~6 MB de HDF5
    res = verify_logs(out, world_engine, sample=100)
    assert res["checked"] == len(logs["episode_id"]) and res["identical"] == res["checked"]


def test_old_world_columns_still_verify(dataset, world_engine, tmp_path):
    """Datos grabados antes de agregar kid_alive (14 columnas): el md5 se calcula sobre las columnas guardadas."""
    import json
    import shutil

    import h5py

    from popwm.world import WORLD_FIELDS

    old = tmp_path / "viejo"
    shutil.copytree(dataset, old)
    keep = [c for c in WORLD_FIELDS if c != "kid_alive"]
    for h5 in (old / "episodes").glob("*.h5"):
        with h5py.File(h5, "r+") as f:
            vec = f["meta/world_vec"][:, [WORLD_FIELDS.index(c) for c in keep]]
            del f["meta/world_vec"]
            f.create_dataset("meta/world_vec", data=vec)
            f["meta/world_vec"].attrs["columns"] = json.dumps(keep)
    out = export_logs(old, tmp_path / "viejo.npz")
    res = verify_logs(out, world_engine, sample=100)
    assert res["checked"] > 0 and res["identical"] == res["checked"]


def test_verify_detects_tampered_actions(dataset, world_engine, tmp_path):
    out = export_logs(dataset, tmp_path / "logs.npz")
    data = dict(np.load(out, allow_pickle=False))
    lo, hi = data["offsets"][0], data["offsets"][1]
    data["masks"][lo:hi] = 1  # todas las teclas del primer episodio cambiadas a «izquierda»
    np.savez_compressed(tmp_path / "roto.npz", **data)
    res = verify_logs(tmp_path / "roto.npz", world_engine, sample=1, seed=0, indices=[0])
    assert res["identical"] == 0
