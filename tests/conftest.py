import os
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "motor: necesita el motor SDLPoP compilado (solo Linux)")


@pytest.fixture(scope="session")
def world_engine():
    """Motor con world.patch (salida --world); las pruebas se saltan si no está compilado."""
    path = Path(os.environ.get("POPWM_WORLD_ENGINE", "")).expanduser()
    if not os.environ.get("POPWM_WORLD_ENGINE") or not (path / "prince").is_file():
        pytest.skip("POPWM_WORLD_ENGINE no apunta a un motor --world compilado")
    return path.resolve()


@pytest.fixture(scope="session")
def engine():
    """Ruta al motor parcheado; las pruebas `motor` se saltan si no existe."""
    path = Path(os.environ.get("POPWM_ENGINE", "")).expanduser()
    if not os.environ.get("POPWM_ENGINE") or not (path / "prince").is_file():
        pytest.skip("POPWM_ENGINE no apunta a un motor compilado")
    return path.resolve()


def _registros(tmp_path_factory, engine, name, rel, workers, **kw):
    """Genera un dataset chico bajo <raíz>/<rel> y lo exporta como <dir>/<name>.npz → (npz, raíz HDF5)."""
    from popwm.data import generate as gen
    from popwm.data.export import export_logs

    root = tmp_path_factory.mktemp(f"hdf5_{name}")
    gen.generate(engine, root / rel, levels=[1], transitions=600, workers=workers, explore_steps=150, seed=4, **kw)
    out = tmp_path_factory.mktemp(f"reg_{name}") / f"{name}.npz"
    return export_logs(root, out), root


@pytest.fixture(scope="session")
def world_registros(tmp_path_factory, world_engine):
    """Registros con mundo y cola de muerte, dos trabajos, grupo «dirigido» de exp_F."""
    return _registros(tmp_path_factory, world_engine, "exp_F", "dirigido", 2, world_cells=True, death_tail=40)


@pytest.fixture(scope="session")
def plain_registros(tmp_path_factory, world_engine):
    """Registros sin mundo (como el piloto), un solo trabajo."""
    return _registros(tmp_path_factory, world_engine, "piloto", "agentes", 1)
