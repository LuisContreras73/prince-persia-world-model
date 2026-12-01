"""Datos de entrenamiento re-simulados EN VIVO desde los registros semilla + teclas.

El motor es determinista (huella idéntica en laptop, nodo de acceso y nodo A100), así que no hace falta
guardar cuadros: cada trabajador elige un episodio, lo re-simula entero (prefijo de Go-Explore + parte
grabada), comprueba el md5 de la parte grabada contra el registro y corta ventanas de entrenamiento:
L cuadros de contexto, las K teclas previas y el cuadro objetivo. El bloque 1 midió 8 674 cuadros/s con 8
procesos en el nodo GPU, 34× lo que consume el ViT L.

Mezcla (diseño § 5.7): grupo «natural» 75 %, «dirigido» (currículo de combate, exp_F/dirigido) 20 % y
«genetico» (trayectorias del agente genético hasta la espada) 5 %; dentro de cada grupo, peso ∝ pasos grabados, y las muertes pesan la mitad. Validación: en
cada (dataset, carpeta) con dos o más trabajos, el trabajo de nombre mayor entero.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import queue as queue_mod
from multiprocessing import shared_memory
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sdlpop_recorder import Game

from popwm.actions import ACTIONS, action_of
from popwm.data.export import load_logs
from popwm.world import WorldGame

ACTION_INDEX = np.array([ACTIONS.index(action_of(m)) for m in range(32)], np.uint8)


def action_index(mask: int) -> int:
    """Índice 0..17 de la acción (0 = sin teclas) para una máscara de 5 bits."""
    return int(ACTION_INDEX[mask])


class TrajectoryMismatch(RuntimeError):
    """La re-simulación no reprodujo los cuadros grabados (md5 distinto)."""


@dataclass
class Trajectory:
    frames: np.ndarray  # uint8 [T, 200, 320, 3]
    actions: np.ndarray  # uint8 [T-1], índice de acción que lleva del cuadro t al t+1
    aux: np.ndarray  # int16 [T, 8], estado del grabador del curso
    world: np.ndarray | None  # int32 [T, F] si el episodio se grabó con --world
    start: int  # índice del primer cuadro grabado (= largo del prefijo)
    tiles: np.ndarray | None = None  # uint8 [T, 1464] baldosas del motor --world (fg, bg, guards_tile)


def simulate(engine: Path, logs: dict, i: int, verify: bool = True) -> Trajectory:
    """Re-simula el episodio i del registro (prefijo + parte grabada)."""
    lo, hi, start = int(logs["offsets"][i]), int(logs["offsets"][i + 1]), int(logs["prefix_len"][i])
    seq = logs["masks"][lo:hi]
    has_world, tail = bool(logs["has_world"][i]), int(logs["death_tail"][i])
    level, seed = int(logs["level"][i]), int(logs["seed"][i])
    game = WorldGame(engine, level, seed, death_tail=tail) if has_world or tail else Game(engine, level, seed)
    frames, aux, world, tiles = [], [], [], []
    with game as g:
        fr = g.frame
        for m in [None, *seq.tolist()]:
            if m is not None:
                fr = g.step(action_of(m))
            frames.append(fr.rgb)
            aux.append(fr.state)
            if has_world:
                world.append(fr.world.vector())
                tiles.append(np.frombuffer(fr.world.tiles, np.uint8))
    frames = np.stack(frames).astype(np.uint8, copy=False)
    if verify:
        md5 = hashlib.md5(np.ascontiguousarray(frames[start:]).tobytes()).hexdigest()
        if md5 != str(logs["md5"][i][0]):
            raise TrajectoryMismatch(f"episodio {logs['episode_id'][i]}: md5 {md5} ≠ {logs['md5'][i][0]}")
    return Trajectory(frames=frames, actions=ACTION_INDEX[seq], aux=np.asarray(aux, np.int16),
                      world=np.asarray(world, np.int32) if has_world else None, start=start,
                      tiles=np.stack(tiles) if has_world else None)


CRUCE_SPAN = 4  # cuadros desde el cruce de sala (incluido) que cuentan como «cruce»


def pick_targets(traj: Trajectory, n: int, rng: np.random.Generator, cruces: float = 0.0) -> np.ndarray:
    """n objetivos en la parte grabada; una fracción `cruces` sale de los cruces de sala.

    Los cruces son <1 % de los pasos y el modelo casi no aprende a dibujar la sala nueva; con `cruces` > 0,
    ~cruces·n objetivos caen en el cuadro donde cambia la sala (aux[:,1]) o en los CRUCE_SPAN−1 siguientes.
    Sin cruces en el episodio, todos son uniformes.
    """
    lo, T = traj.start + 1, len(traj.frames)
    uniform = rng.integers(lo, T, n)
    if cruces <= 0:
        return uniform
    room = traj.aux[:, 1]
    change = np.flatnonzero(room[1:] != room[:-1]) + 1
    near = np.unique((change[:, None] + np.arange(CRUCE_SPAN)[None]).ravel())
    near = near[(near >= lo) & (near < T)]
    if len(near) == 0:
        return uniform
    take = rng.random(n) < cruces
    uniform[take] = rng.choice(near, int(take.sum()))
    return uniform


def windows(traj: Trajectory, n: int, L: int, K: int, rng: np.random.Generator,
            targets: np.ndarray | None = None, spec=None, kid: bool = False,
            cruces: float = 0.0, prev: bool = False) -> dict[str, np.ndarray]:
    """n ventanas (contexto, teclas, objetivo) con objetivos en la parte grabada.

    Antes del primer cuadro, el contexto repite el cuadro 0 y las teclas valen 0 (sin teclas).
    Con `spec` (popwm.model.state), agrega `state` (estado del mundo en el cuadro anterior al objetivo: la
    condición) y `state_next` (en el objetivo: lo que predice la cabeza); −1 si el episodio no tiene mundo.
    Con `kid`, agrega `kid_box` int16 [n,4]: la caja del príncipe en el cuadro OBJETIVO (popwm.model.kid).
    Con `cruces`, sobre-muestrea los cruces de sala (ver `pick_targets`).
    Con `prev`, agrega lo necesario para generar el cuadro t−1 con la propia red (popwm.model.flow.self_force):
    `ctx0` (cuadro t−L−1), `action0` (tecla t−K−1; 0 antes del inicio) y, si corresponde, `state_prev` (estado
    del cuadro t−2) y `kid_box_prev` (caja del príncipe en t−1).
    """
    if targets is None:
        targets = pick_targets(traj, n, rng, cruces)
    targets = np.asarray(targets, np.int64)
    ctx_idx = np.clip(targets[:, None] + np.arange(-L, 0)[None], 0, None)
    act_idx = targets[:, None] + np.arange(-K, 0)[None]
    actions = np.where(act_idx >= 0, traj.actions[np.clip(act_idx, 0, None)], 0).astype(np.int64)
    out = {"ctx": traj.frames[ctx_idx], "target": traj.frames[targets], "actions": actions,
           "room": traj.aux[targets, 1].astype(np.int16)}
    if spec is not None:
        if traj.world is None or traj.tiles is None:
            unknown = np.full((len(targets), len(spec.names)), -1, np.int64)
            out["state"], out["state_next"] = unknown, unknown.copy()
        else:
            from popwm.model.state import extract_states

            states = extract_states(spec, traj.world, traj.tiles, traj.aux)  # [T, V], desde el inicio del nivel
            out["state"], out["state_next"] = states[targets - 1], states[targets]
        if prev:
            out["state_prev"] = (out["state"].copy() if traj.world is None or traj.tiles is None
                                 else states[np.clip(targets - 2, 0, None)])
    if prev:
        out["ctx0"] = traj.frames[np.clip(targets - L - 1, 0, None)]
        a0 = targets - K - 1
        out["action0"] = np.where(a0 >= 0, traj.actions[np.clip(a0, 0, None)], 0).astype(np.int64)
        if kid:
            from popwm.model.kid import kid_box as _kb

            out["kid_box_prev"] = np.array([_kb(a) for a in traj.aux[targets - 1]], np.int16).reshape(-1, 4)
    if kid:
        from popwm.model.kid import kid_box

        out["kid_box"] = np.array([kid_box(a) for a in traj.aux[targets]], np.int16).reshape(-1, 4)
    return out


def group_of(dataset: str, rel: str) -> str:
    if dataset.startswith("genetico"):
        return "genetico"  # trayectorias del agente genético: inicio → placas y rejas → espada
    return "dirigido" if dataset == "exp_F" and rel == "dirigido" else "natural"


@dataclass
class Pool:
    logs: dict[str, dict]
    index: np.ndarray  # int64 [N, 2]: (dataset, episodio) de entrenamiento
    prob: np.ndarray  # float64 [N], suma 1
    val: np.ndarray  # int64 [M, 2]: (dataset, episodio) de validación

    def sample(self, rng: np.random.Generator) -> tuple[str, int]:
        k = int(np.searchsorted(np.cumsum(self.prob), rng.random() * self.prob.sum(), side="right"))
        d, e = self.index[min(k, len(self.index) - 1)]
        return list(self.logs)[int(d)], int(e)


def load_pool(registros_dir: Path, mix: dict[str, float] | None = None, death_weight: float = 0.5) -> Pool:
    mix = mix or {"natural": 0.75, "dirigido": 0.2, "genetico": 0.05}
    logs = {p.stem: load_logs(p) for p in sorted(Path(registros_dir).glob("*.npz"))}
    train, val, weight, group = [], [], [], []
    for d, (name, lg) in enumerate(logs.items()):
        rels = lg["rel"].tolist()
        jobs: dict[str, set] = {}
        for e, m in enumerate(lg["manifests"]):
            jobs.setdefault(rels[e], set()).add(m.get("job"))
        val_job = {r: max(js) for r, js in jobs.items() if len(js) >= 2 and None not in js}
        for e, m in enumerate(lg["manifests"]):
            if rels[e] in val_job and m.get("job") == val_job[rels[e]]:
                val.append((d, e))
                continue
            train.append((d, e))
            group.append(group_of(name, rels[e]))
            weight.append(float(lg["steps"][e]) * (death_weight if m["end_reason"] == "death" else 1.0))
    weight, group = np.asarray(weight), np.asarray(group)
    present = sorted(set(group.tolist()))
    total = sum(mix[g] for g in present)
    prob = np.zeros(len(weight))
    for g in present:
        sel = group == g
        prob[sel] = weight[sel] / weight[sel].sum() * mix[g] / total
    return Pool(logs=logs, index=np.asarray(train, np.int64).reshape(-1, 2), prob=prob,
                val=np.asarray(val, np.int64).reshape(-1, 2))


def _specs(L: int, K: int, n_state: int = 0, height: int = 200, width: int = 320, kid: bool = False,
           prev: bool = False) -> dict:
    out = {"ctx": ((L, height, width, 3), np.dtype(np.uint8)), "target": ((height, width, 3), np.dtype(np.uint8)),
           "actions": ((K,), np.dtype(np.int64)), "room": ((), np.dtype(np.int16))}
    if n_state:
        out["state"] = ((n_state,), np.dtype(np.int64))
        out["state_next"] = ((n_state,), np.dtype(np.int64))
    if kid:
        out["kid_box"] = ((4,), np.dtype(np.int16))
    if prev:
        out["ctx0"] = ((height, width, 3), np.dtype(np.uint8))
        out["action0"] = ((), np.dtype(np.int64))
        if n_state:
            out["state_prev"] = ((n_state,), np.dtype(np.int64))
        if kid:
            out["kid_box_prev"] = ((4,), np.dtype(np.int16))
    return out


def _attach(names: dict[str, str], specs: dict, cap: int):
    shms = {k: shared_memory.SharedMemory(name=n) for k, n in names.items()}
    arrays = {k: np.ndarray((cap, *specs[k][0]), specs[k][1], buffer=shms[k].buf) for k in names}
    return shms, arrays


def _worker(pool: Pool, engine: str, L: int, K: int, seed: int, names: dict[str, str], cap: int,
            free, filled, stop, spec=None, kid: bool = False, cruces: float = 0.0, prev: bool = False) -> None:
    """Toma un bloque de ranuras libres, re-simula un episodio y escribe sus ventanas EN la memoria compartida."""
    rng = np.random.default_rng(seed)
    shms, store = _attach(names, _specs(L, K, len(spec.names) if spec else 0, kid=kid, prev=prev), cap)
    try:
        while not stop.is_set():
            try:
                slots = free.get(timeout=0.5)
            except queue_mod.Empty:
                continue
            traj = None
            while traj is None and not stop.is_set():
                name, e = pool.sample(rng)
                try:
                    traj = simulate(Path(engine), pool.logs[name], e)
                except Exception as exc:  # noqa: BLE001 — se registra y se prueba otro episodio
                    print(f"[cargador] {name}#{e}: {exc!r}", file=sys.stderr, flush=True)
            if traj is None:
                return
            w = windows(traj, len(slots), L, K, rng, spec=spec, kid=kid, cruces=cruces, prev=prev)
            for k, arr in store.items():
                arr[slots] = w[k]
            filled.put(slots)
    finally:
        store.clear()
        for s in shms.values():
            s.close()


class LiveLoader:
    """Lotes de ventanas re-simuladas por `workers` procesos, con los cuadros en MEMORIA COMPARTIDA.

    - Los trabajadores escriben las ventanas directamente en un buffer compartido de `buffer` ranuras; por
      las colas solo viajan bloques de índices. En la A100, mandar los cuadros empaquetados por la cola
      (trozos de 61 MB) dejó a la GPU ~50 % del tiempo esperando.
    - Un hilo del proceso principal arma los lotes por adelantado (`prefetch` listos).
    - Reutilización: de cada lote, solo 1/`reuse` de sus ranuras vuelve a llenarse con datos nuevos; cada
      ventana se usa ~`reuse` veces en promedio y la GPU no queda atada a la velocidad del motor.
    - Con `kid`, cada lote lleva además `kid_box` (caja del príncipe en el objetivo, ver `windows`).
    - Con `cruces`, esa fracción de las ventanas sale de los cruces de sala (ver `pick_targets`).
    """

    def __init__(self, pool: Pool, engine: Path, *, batch: int, L: int = 4, K: int = 8, workers: int = 16,
                 windows_per_traj: int = 64, buffer: int = 4096, seed: int = 0, prefetch: int = 3,
                 reuse: float = 2.0, spec=None, kid: bool = False, cruces: float = 0.0, prev: bool = False):
        self.batch, self.W, self.reuse = batch, windows_per_traj, reuse
        self.cap = max(windows_per_traj, buffer // windows_per_traj * windows_per_traj)
        self.min_fill = min(self.cap, max(batch, self.cap // 4))
        self.rng = np.random.default_rng(seed)
        self.produced = self.consumed = self.prepared = 0
        self.work_s, self.queue_bytes = 0.0, 0
        self.error: BaseException | None = None
        self.ready: queue_mod.Queue = queue_mod.Queue(maxsize=prefetch)
        specs = _specs(L, K, len(spec.names) if spec else 0, kid=kid, prev=prev)
        self.shms = {k: shared_memory.SharedMemory(create=True, size=max(1, self.cap * int(np.prod(sh)) * dt.itemsize))
                     for k, (sh, dt) in specs.items()}
        self.store = {k: np.ndarray((self.cap, *specs[k][0]), specs[k][1], buffer=self.shms[k].buf) for k in specs}
        # spawn, no fork: en el entrenamiento el proceso ya tiene hilos (torch, CUDA) y fork() puede trabar a los hijos.
        ctx = mp.get_context("spawn")
        self.free, self.filled, self.stop = ctx.Queue(), ctx.Queue(), ctx.Event()
        for start in range(0, self.cap, windows_per_traj):
            self.free.put(np.arange(start, start + windows_per_traj, dtype=np.int64))
        names = {k: s.name for k, s in self.shms.items()}
        self.procs = [ctx.Process(target=_worker, daemon=True,
                                  args=(pool, str(engine), L, K, seed * 1000 + k, names, self.cap, self.free,
                                        self.filled, self.stop, spec, kid, cruces, prev))
                      for k in range(workers)]
        for p in self.procs:
            p.start()
        self.thread = threading.Thread(target=self._produce, daemon=True)
        self.thread.start()

    @property
    def stats(self) -> dict[str, float]:
        return {"producidas": self.produced, "consumidas": self.consumed, "listos": self.prepared,
                "ms_por_lote": 1e3 * self.work_s / max(1, self.prepared),
                "bytes_cola_por_ventana": self.queue_bytes / max(1, self.produced)}

    def _receive(self, block: bool) -> np.ndarray | None:
        try:
            slots = self.filled.get(block=block, timeout=120 if block else None)
        except queue_mod.Empty:
            if block and not any(p.is_alive() for p in self.procs):
                raise RuntimeError("Los trabajadores del cargador murieron sin producir datos (ver stderr).")
            return None
        self.produced += len(slots)
        self.queue_bytes += slots.nbytes
        return slots

    def _produce(self) -> None:
        ready = np.zeros(0, np.int64)
        recycle = np.zeros(0, np.int64)
        try:
            while not self.stop.is_set():
                while True:  # recibir lo que ya llegó (solo índices: es barato); bloquear si falta llenar
                    got = self._receive(block=len(ready) < self.min_fill)
                    if got is None:
                        break
                    ready = np.concatenate([ready, got])
                if self.stop.is_set():
                    return
                t = time.perf_counter()
                pick = self.rng.choice(len(ready), self.batch, replace=False)
                b = {k: v[ready[pick]] for k, v in self.store.items()}  # copia: la ranura puede reescribirse
                n_new = int(round(self.batch / self.reuse))
                if len(ready) - n_new >= self.min_fill:
                    out = pick[:n_new]
                    recycle = np.concatenate([recycle, ready[out]])
                    ready = np.delete(ready, out)
                    while len(recycle) >= self.W:
                        self.free.put(recycle[:self.W].copy())
                        recycle = recycle[self.W:]
                self.work_s += time.perf_counter() - t
                while not self.stop.is_set():
                    try:
                        self.ready.put(b, timeout=0.5)
                        self.prepared += 1
                        break
                    except queue_mod.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001 — se re-lanza en el hilo que itera
            self.error = exc

    def __iter__(self):
        while True:
            try:
                b = self.ready.get(timeout=1.0)
            except queue_mod.Empty:
                if self.error is not None:
                    raise RuntimeError("El cargador falló") from self.error
                continue
            self.consumed += self.batch
            yield b

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=10)
        for q in (self.free, self.filled):
            try:
                while True:
                    q.get_nowait()
            except (queue_mod.Empty, OSError, ValueError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                p.join()
        for q in (self.free, self.filled):
            q.cancel_join_thread()
            q.close()
        self.store = {}
        for s in self.shms.values():
            s.close()
            s.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
