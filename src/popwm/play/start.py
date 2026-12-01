"""Condición inicial del juego: los primeros L cuadros reales del nivel 1 (semilla 0, sin teclas).

Es el ÚNICO uso del motor en la interfaz y ocurre antes de jugar, igual que en GameNGen y DIAMOND, que
arrancan desde cuadros reales. El archivo queda fuera del repo (imágenes del juego).

Con `--world-engine` (motor con world.patch) guarda además el estado del mundo del último cuadro de inicio
(`state`, int64 [V]) y los nombres de sus variables (`state_names`): la condición inicial de un modelo con
estado (popwm.model.state).

Uso:  python -m popwm.play.start --engine MOTOR [--world-engine MOTOR_WORLD] [--out data/inicio_nivel1.npz]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sdlpop_recorder import Game


def initial_state(world_engine: Path, L: int = 4, kid: bool = False,
                  completo: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estado int64 [V], nombres, cuadro RGB) del nivel 1 tras los mismos L-1 pasos sin teclas."""
    from popwm.model.state import extract_states, level_state_spec
    from popwm.world import WorldGame

    spec = level_state_spec(world_engine, 1, kid=kid, completo=completo)
    with WorldGame(world_engine, 1, 0) as g:
        frs = [g.frame]
        for _ in range(L - 1):
            frs.append(g.step(()))
    vec = np.stack([f.world.vector() for f in frs])
    tiles = np.stack([np.frombuffer(f.world.tiles, np.uint8) for f in frs])
    states = extract_states(spec, vec, tiles, np.asarray([f.state for f in frs]))  # trayectoria desde el inicio
    return states[-1].astype(np.int64), np.array(spec.names), frs[-1].rgb


def make_start(engine: Path, out: Path = Path("data/inicio_nivel1.npz"), L: int = 4,
               world_engine: Path | None = None) -> Path:
    out = Path(out)
    with Game(engine, 1, 0) as g:
        frames = [g.frame.rgb]
        for _ in range(L - 1):
            frames.append(g.step(()).rgb)
    extra = {}
    if world_engine is not None:
        state, names, rgb = initial_state(Path(world_engine), L)
        if not np.array_equal(rgb, frames[-1]):  # el estado debe ser el del mismo cuadro
            raise RuntimeError("El motor --world no reprodujo el último cuadro de inicio.")
        state_k, names_k, _ = initial_state(Path(world_engine), L, kid=True)  # con la pose del príncipe
        extra = {"state": state, "state_names": names, "state_principe": state_k, "state_names_principe": names_k}
        state_c, names_c, _ = initial_state(Path(world_engine), L, completo=True)  # + guardia y cruce de sala
        from popwm.model.state import level_state_spec

        extra |= {"state_completo": state_c, "state_names_completo": names_c,
                  "links": np.array(level_state_spec(Path(world_engine), 1).links, np.int64)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=np.stack(frames).astype(np.uint8), **extra)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="popwm.play.start")
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--world-engine", type=Path, help="motor --world: guarda también el estado del mundo inicial")
    p.add_argument("--out", type=Path, default=Path("data/inicio_nivel1.npz"))
    a = p.parse_args()
    print(make_start(a.engine, a.out, world_engine=a.world_engine))
