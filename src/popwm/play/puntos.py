"""Puntos de partida para la demostración: momentos reales del nivel 1 sacados de los registros.

Llegar a la espada (sala 15) pide ~7 cruces de sala con rejas a tiempo; el profesor puede no lograrlo en
unos minutos. Por eso la interfaz ofrece, además del comienzo del nivel, dos puntos (F2 y F3):
  espada   el príncipe vivo en la sala de la espada, todavía sin ella
  guardia  con la espada y vivo, en una sala vecina a la de un guardia que sigue vivo, o ya en la sala del
           guardia antes del combate (sin desenvainar y con el guardia sin daño)
Se buscan re-simulando episodios con el motor --world (determinista), primero en exp_F y luego en
nivel1_v1, repartidos a lo largo de cada archivo. Entre los candidatos gana la vida más alta (herido, el
combate está perdido), luego «guardia» dentro de su sala antes que en una vecina, luego el orden; la
búsqueda para apenas los dos tienen vida completa (en los datos reales casi no pasa: con la espada el
príncipe ya suele estar herido por las caídas). Cada punto guarda los L cuadros que terminan en él, las 16
teclas previas y el estado del mundo (`extract_states`). Como el inicio del nivel, el archivo queda fuera
del repo (imágenes del juego).

Uso:  python -m popwm.play.puntos --engine E --world-engine W --registros DIR [--out data/puntos_nivel1.npz]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np

from popwm.agents.cells import level_file
from popwm.data.export import load_logs
from popwm.game.level import Level
from popwm.model.state import extract_states, level_state_spec
from popwm.train.data import Trajectory, simulate
from popwm.world import WORLD_FIELDS

POINTS = ("espada", "guardia")
SOURCES = ("exp_F", "nivel1_v1")  # en orden de preferencia
HIST = 16  # teclas previas guardadas (la red usa las últimas K)
SETTLE = 4  # pasos dentro de la sala antes del punto: el contexto de la red ya muestra la sala nueva
SWORD_DRAWN = 2  # aux[7] del grabador: espada desenvainada
HP_LEVELS = (3, 2, 1)  # vida mínima, de la preferida (completa en el nivel 1) a la aceptable
# Rango de un punto, del mejor al peor: primero la vida (herido, el combate de la demostración está perdido),
# luego «guardia» dentro de su sala antes del combate (True) antes que en una sala vecina (False).
RANKS = tuple((hp, inside) for hp in HP_LEVELS for inside in (True, False))
_GHP, _GHPMAX = WORLD_FIELDS.index("guard_hp"), WORLD_FIELDS.index("guard_hp_max")


def sword_room_of(lv: Level) -> int:
    """Sala donde está la espada en el archivo de nivel (15 en el nivel 1)."""
    return next(o.room for o in lv.objects if o.kind == "espada")


def guard_neighbors(lv: Level) -> dict[int, set[int]]:
    """Sala de cada guardia → salas vecinas (enlaces en cualquier sentido)."""
    out = {}
    for r in lv.guards:
        near = {x for x in lv.links[r] if x} | {s for s, links in lv.links.items() if r in links}
        out[r] = near - {r}
    return out


def pick_index(ok: np.ndarray, target: np.ndarray | None = None, settle: int = SETTLE) -> int | None:
    """Índice del punto en una trayectoria. Recorre los tramos seguidos de `ok`: en el primero que toca
    `target` (por defecto, el primero) devuelve el primer cuadro de `target` + `settle`, sin salir del tramo;
    si ninguno lo toca, el último cuadro del primer tramo. None si `ok` nunca se cumple."""
    ok = np.asarray(ok, bool)
    target = ok if target is None else ok & np.asarray(target, bool)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return None
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
    for s, e in zip(starts, ends):
        hit = np.flatnonzero(target[s:e + 1])
        if len(hit):
            return int(min(s + hit[0] + settle, e))
    return int(ends[0])


def find_points(spec, states: np.ndarray, vec: np.ndarray, aux: np.ndarray, sword: int,
                neighbors: dict[int, set[int]], min_hp: int = 1, guard_room_only: bool = False) -> dict[str, int]:
    """Índices de los puntos «espada» y «guardia» presentes en una trayectoria (estados [T,V] acumulados),
    con el príncipe vivo y con al menos `min_hp` de vida. Con `guard_room_only`, «guardia» solo vale dentro
    de la sala del guardia antes del combate (no en las vecinas)."""
    col = {n: states[:, k] for k, n in enumerate(spec.names)}
    room, has = col["sala"], col["espada"]
    alive = (col["vivo"] == 1) & (col.get("vida", min_hp) >= min_hp)
    found = {}
    i = pick_index(alive & (room == sword) & (has == 0))
    if i is not None:
        found["espada"] = i
    vec, aux = np.asarray(vec), np.asarray(aux)
    calm = (aux[:, 7] != SWORD_DRAWN) & (vec[:, _GHP] == vec[:, _GHPMAX])  # antes del combate
    for r in sorted(neighbors):
        guard = (col.get(f"guardia:{r}", 1) == 1) & (col.get(f"guardia_muerto:{r}", 0) == 0)
        near = np.zeros(len(room), bool) if guard_room_only else np.isin(room, sorted(neighbors[r]))
        ok = alive & (has == 1) & guard & (near | ((room == r) & calm))
        i = pick_index(ok, room == r)
        if i is not None:
            found["guardia"] = i
            break
    return found


def best_points(results) -> dict[str, tuple[tuple, object, int]]:
    """Elige cada punto entre los resultados de los episodios, en orden de preferencia: `results` da
    (origen, {rango: {punto: índice}}) con los rangos de RANKS. Gana el mejor rango y, a igual rango, el
    primero → {punto: (rango, origen, índice)}. Deja de consumir `results` cuando todos tienen el mejor rango."""
    best: dict[str, tuple[tuple, object, int]] = {}
    for origin, res in results:
        for rank in RANKS:
            for name, i in res.get(rank, {}).items():
                if name not in best or RANKS.index(rank) < RANKS.index(best[name][0]):
                    best[name] = (rank, origin, i)
        if all(n in best and best[n][0] == RANKS[0] for n in POINTS):
            break
    return best


def point_at(traj: Trajectory, states: np.ndarray, i: int, L: int = 16, H: int = HIST) -> dict[str, np.ndarray]:
    """Los L cuadros que terminan en i (repitiendo el 0 si faltan), las H teclas previas (0 si faltan) y el estado."""
    frames = traj.frames[np.clip(np.arange(i - L + 1, i + 1), 0, None)]
    act = np.arange(i - H, i)
    actions = np.where(act >= 0, traj.actions[np.clip(act, 0, None)], 0).astype(np.int64)
    return {"frames": frames.astype(np.uint8), "actions": actions, "state": states[i].astype(np.int64)}


@lru_cache(maxsize=4)
def _logs(path: str) -> dict:
    return load_logs(path)


@lru_cache(maxsize=2)
def _spec(world_engine: str):
    return level_state_spec(Path(world_engine), 1)


def _trajectory(world_engine: str, path: str, e: int) -> tuple[Trajectory, np.ndarray]:
    traj = simulate(Path(world_engine), _logs(path), e)
    return traj, extract_states(_spec(world_engine), traj.world, traj.tiles, traj.aux)


def _scan(job) -> dict[tuple, dict[str, int]]:
    world_engine, path, e, sword, neighbors = job
    try:
        traj, states = _trajectory(world_engine, path, e)
    except Exception as exc:  # noqa: BLE001 — se informa y se sigue con otro episodio
        print(f"[puntos] {Path(path).stem}#{e}: {exc!r}", file=sys.stderr, flush=True)
        return {}
    spec = _spec(world_engine)
    return {(hp, inside): find_points(spec, states, traj.world, traj.aux, sword, neighbors, hp, inside)
            for hp, inside in RANKS}


def _episodes(registros_dir: Path, max_episodes: int, sources) -> list[tuple[str, int]]:
    """Episodios de nivel 1 con mundo, repartidos a lo largo de cada archivo, en orden de preferencia."""
    files = [Path(registros_dir) / f"{s}.npz" for s in sources if (Path(registros_dir) / f"{s}.npz").is_file()]
    if not files:
        raise FileNotFoundError(f"No hay {', '.join(s + '.npz' for s in sources)} en {registros_dir}")
    out = []
    for f in files:
        logs = _logs(str(f))
        idx = np.flatnonzero(logs["has_world"] & (logs["level"] == 1))
        k = min(len(idx), max_episodes // len(files))
        if k:
            out += [(str(f), int(idx[j])) for j in np.unique(np.linspace(0, len(idx) - 1, k).round().astype(int))]
    return out


def make_points(engine: Path, world_engine: Path, registros_dir: Path, out: Path = Path("data/puntos_nivel1.npz"),
                L: int = 16, max_episodes: int = 400, workers: int = 8, sword_room: int | None = None,
                sources=SOURCES) -> Path:
    """Busca los puntos y los guarda en `out`: `puntos` (los hallados), `names` (variables del estado) y, por
    punto P: P_frames [L,H,W,3], P_actions [16], P_state [V], P_registro, P_episodio, P_indice (origen).

    `engine` da el archivo de nivel (enlaces, guardias, sala de la espada; `sword_room` la reemplaza) y
    `world_engine` re-simula. Guarda los que encuentre; si no encuentra ninguno, RuntimeError (y no escribe).
    """
    lv = Level.from_bytes(level_file(Path(engine), 1).read_bytes())
    sword = sword_room_of(lv) if sword_room is None else int(sword_room)
    neighbors = guard_neighbors(lv)
    we = str(Path(world_engine))
    jobs = [(we, path, e, sword, neighbors) for path, e in _episodes(registros_dir, max_episodes, sources)]
    with ExitStack() as stack:
        results = map(_scan, jobs)
        if workers > 1:
            ex = stack.enter_context(ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")))
            stack.callback(ex.shutdown, cancel_futures=True)  # si para antes, no esperar al resto
            results = ex.map(_scan, jobs)
        found = best_points(((path, e), res) for (_, path, e, _, _), res in zip(jobs, results))  # en orden
    if not found:
        raise RuntimeError(f"Ningún punto de partida en {len(jobs)} episodios de {registros_dir}")
    spec = _spec(we)
    data = {"puntos": np.array([p for p in POINTS if p in found]), "names": np.array(spec.names)}
    spec_k = level_state_spec(Path(we), 1, kid=True)  # además, el estado con la pose del príncipe
    data["names_principe"] = np.array(spec_k.names)
    spec_c = level_state_spec(Path(we), 1, completo=True)  # y el completo (guardia y cruce de sala)
    data["names_completo"] = np.array(spec_c.names)
    for name, (_, (path, e), i) in found.items():
        traj, states = _trajectory(we, path, e)
        data.update({f"{name}_{k}": v for k, v in point_at(traj, states, i, L).items()})
        data[f"{name}_state_principe"] = extract_states(spec_k, traj.world, traj.tiles, traj.aux)[i].astype(np.int64)
        data[f"{name}_state_completo"] = extract_states(spec_c, traj.world, traj.tiles, traj.aux)[i].astype(np.int64)
        data.update({f"{name}_registro": np.array(Path(path).stem), f"{name}_episodio": np.array(e),
                     f"{name}_indice": np.array(i)})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def main() -> None:
    from PIL import Image

    p = argparse.ArgumentParser(prog="popwm.play.puntos", description="Puntos de partida de la demostración")
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--world-engine", type=Path, required=True)
    p.add_argument("--registros", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/puntos_nivel1.npz"))
    p.add_argument("--max-episodes", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = make_points(a.engine, a.world_engine, a.registros, a.out, max_episodes=a.max_episodes, workers=a.workers)
    z = np.load(out)
    names = z["names"].tolist()
    for name in z["puntos"].tolist():
        png = out.parent / f"punto_{name}.png"
        Image.fromarray(z[f"{name}_frames"][-1]).save(png)
        d = dict(zip(names, z[f"{name}_state"].tolist()))
        print(f"{name}: {z[f'{name}_registro']} episodio {int(z[f'{name}_episodio'])} cuadro {int(z[f'{name}_indice'])}"
              f"  (sala {d['sala']}, espada {d['espada']}, vida {d['vida']})  -> {png}")
    missing = [n for n in POINTS if n not in z["puntos"].tolist()]
    if missing:
        print(f"Aviso: no se encontró {', '.join(missing)}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
