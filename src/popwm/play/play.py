"""Interfaz jugable: el world model a 12 pasos/s con el teclado, SIN el motor.

Controles iguales a los del grabador del curso (`sdlpop_recorder.human`): flechas o WASD y Shift;
F8 pausa, F9 vuelve al inicio del nivel, F10 sale. F1 muestra la latencia de la red (p50 y p95 de los
últimos 120 pasos) y, si el modelo tiene estado del mundo, la espada, la sala y la vida que «cree» el
modelo, para la defensa. El teclado se lee como en `human.py`: cuenta lo que está apretado y lo que se
tocó desde el paso anterior; si la red se atrasa, el juego se hace más lento pero no acumula pasos
pendientes.

Con estado del mundo (y el inicio hecho con `popwm.play.start --world-engine`), la red arrastra su propio
estado. La muerte sigue a los datos: mientras el príncipe muere la red recibe «sin teclas» (así se grabó
la animación) y, al terminar los 40 pasos grabados, el último cuadro queda quieto sin llamar a la red
hasta que se toca una tecla del juego o Enter; entonces vuelve al comienzo del nivel, como el juego real.

Con `--puntos` (popwm.play.puntos), F2 arranca con la espada a la vista y F3 con la espada cerca de un
guardia; F9 y la muerte siguen volviendo al comienzo del nivel.

Uso (laptop, sesión gráfica):  python -m popwm.play.play --ckpt runs/f1/ultimo.pt [--puntos data/puntos_nivel1.npz]
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
from sdlpop_recorder.engine import action_mask

from popwm.eval.rollout import model_step_fn
from popwm.train.data import action_index


def buttons_mask(held: set[int], pressed: set[int], keymap: dict[int, str]) -> int:
    """Máscara del paso: teclas apretadas ∪ tocadas desde el paso anterior, normalizadas por el motor."""
    return action_mask(tuple(keymap[k] for k in held | pressed if k in keymap))


def next_deadline(deadline: float, now: float, period: float) -> float:
    """Regla de `human.py`: si el paso se atrasó, el siguiente se cuenta desde ahora (sin ráfagas)."""
    return max(deadline + period, now)


DEATH_TAIL = 40  # pasos de animación de muerte grabados (sin teclas) hasta «Press Button to Continue»


def effective_mask(mask: int, dead_steps: int) -> int:
    """Máscara que recibe la red: mientras el príncipe muere, 0 (los datos grabaron la muerte sin teclas)."""
    return 0 if dead_steps > 0 else mask


def should_freeze(dead_steps: int, tail: int = DEATH_TAIL) -> bool:
    """Al terminar la cola de muerte no hay datos de lo que sigue: se congela el último cuadro sin llamar a la red."""
    return dead_steps >= tail


def should_restart(dead_steps: int, key_pressed: bool, tail: int = DEATH_TAIL) -> bool:
    """Reinicio automático como el juego real: tras la animación de muerte (`tail` pasos, lo que dura la
    cola grabada hasta «Press Button to Continue»), cualquier tecla del juego vuelve al comienzo."""
    return should_freeze(dead_steps, tail) and key_pressed


class PlaySession:
    """Estado del juego sin motor: contexto de L cuadros, las K teclas previas y, si la red lo tiene, el
    estado del mundo (`state`, int64 [V]) que la red predice y vuelve a recibir en cada paso.

    `dead_steps` cuenta los pasos seguidos con «vivo» = 0 (0 si la red no tiene estado o faltan los nombres).
    Sin estado del mundo, `state` es None.
    """

    def __init__(self, net, start_frames: np.ndarray, K: int = 8, steps: int = 4, device: str = "cuda",
                 start_state: np.ndarray | None = None, state_names=None, links=None):
        self.L, self.K = net.cfg.ctx, K
        self.start = self._context(start_frames)
        V = len(net.cfg.state_classes)
        self.state_names = tuple(state_names) if state_names is not None and V else None
        # Los nombres le dan al canal del príncipe (cfg.kid_channel) la caja de la pose actual y de la predicha.
        self.step_fn = model_step_fn(net, steps, device, state_names=self.state_names, links=links)
        self.start_state = None
        if V:
            self.start_state = np.full(V, -1, np.int64) if start_state is None else np.array(start_state, np.int64)
            if self.start_state.shape != (V,):
                raise ValueError(f"estado inicial de largo {self.start_state.shape} ≠ ({V},) de la red")
        self._alive = self.state_names.index("vivo") if self.state_names and "vivo" in self.state_names else None
        self.reset()

    def _context(self, frames: np.ndarray) -> np.ndarray:
        """Los últimos L cuadros; como el cargador, si faltan se repite el primero."""
        f = np.asarray(frames, np.uint8)
        return np.concatenate([np.repeat(f[:1], max(0, self.L - len(f)), axis=0), f])[-self.L:]

    def _set(self, frames: np.ndarray, history: np.ndarray, state: np.ndarray | None) -> None:
        self.ctx = self._context(frames)
        self.history = history
        self.dead_steps = 0
        self.state = None
        if self.start_state is not None:
            V = len(self.start_state)
            self.state = np.full(V, -1, np.int64) if state is None else np.array(state, np.int64)
            self.step_fn.reset_state(self.state)  # valida el largo

    def reset(self) -> None:
        """Vuelve al comienzo del nivel (F9 y reinicio tras morir)."""
        self._set(self.start, np.zeros(self.K, np.int64), self.start_state)

    def load_point(self, frames: np.ndarray, actions: np.ndarray, state: np.ndarray | None = None) -> None:
        """Arranca desde un punto de partida (popwm.play.puntos): sus últimos L cuadros, sus últimas K teclas
        (rellenadas con 0 a la izquierda) y su estado del mundo (None = desconocido; se ignora sin estado)."""
        a = np.asarray(actions, np.int64)[-self.K:]
        self._set(frames, np.concatenate([np.zeros(self.K - len(a), np.int64), a]), state)

    def step(self, mask: int) -> tuple[np.ndarray, float]:
        self.history = np.append(self.history[1:], action_index(effective_mask(mask, self.dead_steps)))
        t = time.perf_counter()
        frame = self.step_fn(self.ctx, self.history)
        ms = (time.perf_counter() - t) * 1e3
        self.ctx = np.concatenate([self.ctx[1:], frame[None]])
        if self.state is not None:
            self.state = self.step_fn.last_state.copy()
            dying = self._alive is not None and self.state[self._alive] == 0
            self.dead_steps = self.dead_steps + 1 if dying else 0
        return frame, ms


def load_points(path: Path, names) -> dict[str, tuple]:
    """Puntos de partida → {nombre: (cuadros, teclas, estado)}; el estado solo si sus variables son `names`.

    El archivo puede traer dos estados por punto: el base (`P_state`, `names`) y el que agrega la pose del
    príncipe (`P_state_principe`, `names_principe`); se usa el que coincida con `names`.
    """
    z = np.load(path)
    for suf in ("", "_principe", "_completo"):
        if names is not None and f"names{suf}" in z.files and z[f"names{suf}"].tolist() == list(names):
            return {p: (z[f"{p}_frames"], z[f"{p}_actions"], z[f"{p}_state{suf}"]) for p in z["puntos"].tolist()}
    if names is not None:
        print("Aviso: las variables de estado de los puntos no coinciden con las del inicio: se cargan sin estado.")
    return {p: (z[f"{p}_frames"], z[f"{p}_actions"], None) for p in z["puntos"].tolist()}


def run(ckpt: Path, start: Path, scale: int = 2, hz: float = 12.0, steps: int = 4, puntos: Path | None = None) -> None:
    import pygame as pg
    import torch

    from popwm.train.train import load_weights

    net, cfg = load_weights(ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(start)
    V = len(cfg.state_classes)
    # El inicio trae el estado base y, si existe, el que agrega la pose del príncipe: se usa el del largo de la red.
    suf = next((s for s in ("_completo", "_principe") if V and f"state{s}" in z.files and len(z[f"state{s}"]) == V), "")
    state = z[f"state{suf}"] if f"state{suf}" in z.files else None
    names = z[f"state_names{suf}"].tolist() if f"state_names{suf}" in z.files else None
    if cfg.state_classes and state is None:
        print("Aviso: el inicio no trae estado del mundo (rehacerlo con popwm.play.start --world-engine): "
              "el modelo parte sin saberlo y no hay reinicio automático al morir.")
    if getattr(cfg, "kid_channel", False) and names is None:
        print("Aviso: el modelo tiene canal del príncipe pero el inicio no trae los nombres del estado: "
              "la máscara del príncipe va en ceros.")
    links = z["links"] if "links" in z.files else None  # estado completo: la sala nueva sale de la tabla de vecinos
    if names is not None and "cruce" in names and links is None:
        print("Aviso: el modelo predice cruces de sala pero el inicio no trae la tabla de vecinos: "
              "la sala sale de la cabeza (rehacer el inicio con popwm.play.start).")
    session = PlaySession(net, z["frames"], K=cfg.hist, steps=steps, device=device, start_state=state,
                          state_names=names, links=links)
    points = load_points(puntos, names) if puntos is not None else {}
    keymap = {pg.K_LEFT: "left", pg.K_a: "left", pg.K_RIGHT: "right", pg.K_d: "right", pg.K_UP: "up",
              pg.K_w: "up", pg.K_DOWN: "down", pg.K_s: "down", pg.K_LSHIFT: "shift", pg.K_RSHIFT: "shift"}
    point_keys = {k: p for k, p in ((pg.K_F2, "espada"), (pg.K_F3, "guardia")) if p in points}
    hints = "".join(f"F{2 + i} {p} · " for i, p in enumerate(("espada", "guardia")) if p in points)
    pg.init()
    size = (320 * scale, 200 * scale)
    bar = 48  # dos líneas: controles y, con F1, latencia y estado
    screen = pg.display.set_mode((size[0], size[1] + bar))
    pg.display.set_caption("World model · Prince of Persia, nivel 1")
    font = pg.font.SysFont(None, 22)
    held, pressed, lat = set(), set(), deque(maxlen=120)
    paused, overlay, tapped, n = False, False, False, 0
    origin = "Inicio del nivel"
    frame, period = session.ctx[-1], 1 / hz
    deadline, clock = time.monotonic(), pg.time.Clock()
    while True:
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_F10):
                pg.quit()
                return
            if e.type == pg.KEYUP:
                held.discard(e.key)
            elif e.type == pg.KEYDOWN and not getattr(e, "repeat", False):
                if e.key == pg.K_F9:
                    session.reset()
                    frame, n, origin = session.ctx[-1], 0, "Inicio del nivel"
                elif e.key in point_keys:
                    session.load_point(*points[point_keys[e.key]])
                    frame, n, origin = session.ctx[-1], 0, f"Punto {point_keys[e.key]}"
                elif e.key == pg.K_F8:
                    paused, deadline, tapped = not paused, time.monotonic(), False
                    held.clear()
                    pressed.clear()
                elif e.key == pg.K_F1:
                    overlay = not overlay
                elif not paused and e.key in keymap:
                    held.add(e.key)
                    pressed.add(e.key)
                    tapped = True
                elif not paused and e.key in (pg.K_RETURN, pg.K_KP_ENTER):
                    tapped = True
        now = time.monotonic()
        frozen = should_freeze(session.dead_steps)
        if not paused and now >= deadline:
            if frozen:
                # Fin de la cola de muerte: no hay datos de lo que sigue; el cuadro queda quieto sin llamar a
                # la red hasta una tecla nueva («Press Button to Continue») que vuelve al comienzo del nivel.
                if should_restart(session.dead_steps, tapped):
                    session.reset()
                    frame, n, origin = session.ctx[-1], 0, "Inicio del nivel"
            else:
                frame, ms = session.step(buttons_mask(held, pressed, keymap))
                lat.append(ms)
                n += 1
            pressed.clear()
            tapped = False
            deadline = next_deadline(deadline, now, period)
        image = pg.image.frombuffer(np.ascontiguousarray(frame).tobytes(), (320, 200), "RGB")
        screen.blit(pg.transform.scale(image, size), (0, 0))
        pg.draw.rect(screen, (27, 27, 32), (0, size[1], size[0], bar))
        if paused:
            status = "En pausa  |  F8 continuar"
        elif should_freeze(session.dead_steps):
            status = f"{origin}  ·  paso {n}  |  Murió: una tecla para volver al inicio"
        else:
            status = f"{origin}  ·  paso {n}  |  {hints}F8 pausa · F9 inicio · F10 salir"
        screen.blit(font.render(status, True, (241, 240, 230)), (8, size[1] + 6))
        if overlay:
            info = []
            if lat:
                arr = np.sort(np.asarray(lat))
                info.append(f"red: p50 {arr[len(arr) // 2]:.1f} ms · p95 {arr[int(0.95 * (len(arr) - 1))]:.1f} ms")
            if session.state is not None and session.state_names:
                d = dict(zip(session.state_names, session.state.tolist()))
                info.append(" · ".join(f"{k} {d[k]}" for k in ("espada", "sala", "vida") if k in d))
            screen.blit(font.render("  |  ".join(info), True, (241, 240, 230)), (8, size[1] + 26))
        pg.display.flip()
        clock.tick(120)


def main() -> None:
    p = argparse.ArgumentParser(prog="popwm.play.play", description="Jugar el world model (sin motor)")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--start", type=Path, default=Path("data/inicio_nivel1.npz"))
    p.add_argument("--puntos", type=Path, help="puntos de partida (popwm.play.puntos): F2 espada, F3 guardia")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--scale", type=int, default=2)
    a = p.parse_args()
    run(a.ckpt, a.start, a.scale, steps=a.steps, puntos=a.puntos)


if __name__ == "__main__":
    main()
