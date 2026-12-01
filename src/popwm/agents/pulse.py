"""Capa 0: el «pulso humano». Convierte una intención (acción, pasos) en teclas por paso.

Un humano no cambia de tecla en el paso exacto (reacción), no mantiene siempre lo mismo (variación),
a veces aprieta una tecla de más (desliz) y suelta todo un rato (hueco). `calibrate` mide esas
cantidades en grabaciones reales para ajustar los parámetros.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from popwm.actions import ACTIONS, Action, action_of, mask_of

GAP_MAX = 8  # tope del hueco en pasos, para que la duración quede acotada
_INDEX = {mask_of(a): i for i, a in enumerate(ACTIONS)}


def _slip_keys(action: Action) -> list[str]:
    """Teclas que un desliz puede AGREGAR sin invertir la intención.

    Nunca izquierda/derecha/abajo: como el motor da prioridad a izquierda y a arriba, un desliz con
    'left' convertiría «correr a la derecha» en «correr a la izquierda» (sesgo de dirección en los datos).
    'up' solo si la acción no lleva ya una dirección vertical (sobre 'down' la invertiría).
    """
    keys = [] if "shift" in action else ["shift"]
    if not {"up", "down"} & set(action):
        keys.append("up")
    return keys


@dataclass(frozen=True)
class PulseParams:
    reaction: tuple[int, int] = (0, 3)  # pasos (mín, máx) que se mantiene la acción anterior al cambiar
    hold_jitter: int = 1  # ± pasos sobre la duración pedida
    slip_prob: float = 0.03  # probabilidad por paso de apretar una tecla de más
    gap_prob: float = 0.1  # probabilidad de soltar todo al terminar la intención
    gap_mean: float = 2.0  # duración media del hueco (geométrica, con tope GAP_MAX)


class Pulse:
    def __init__(self, params: PulseParams, rng: np.random.Generator):
        self.params, self.rng = params, rng
        self.last: Action = ()

    def render(self, action: Action, steps: int, exact: bool = False) -> list[Action]:
        """Teclas por paso para mantener `action` unos `steps` pasos, con imperfecciones humanas.

        `exact=True` entrega la intención tal cual: para ráfagas cuyo sentido es el ritmo exacto
        (girar en cada paso, aporrear), donde la reacción y la variación las destruirían.
        """
        if exact:
            self.last = action
            return [action] * steps
        p, rng = self.params, self.rng
        out: list[Action] = []
        if action != self.last:
            out += [self.last] * int(rng.integers(p.reaction[0], p.reaction[1] + 1))
        n = max(1, steps + int(rng.integers(-p.hold_jitter, p.hold_jitter + 1)))
        keys = _slip_keys(action) if action else []  # quieto es quieto: sin deslices sobre ()
        for _ in range(n):
            if keys and rng.random() < p.slip_prob:
                out.append(action_of(mask_of(action + (keys[rng.integers(len(keys))],))))
            else:
                out.append(action)
        if p.gap_prob and rng.random() < p.gap_prob:
            out += [()] * min(GAP_MAX, int(rng.geometric(1 / p.gap_mean)))
        self.last = out[-1]
        return out


@dataclass
class PulseStats:
    hold_hist: dict[int, np.ndarray]  # máscara → largos de cada pulsación sostenida
    transitions: np.ndarray  # (18, 18) conteos de acción → siguiente acción distinta
    idle_fraction: float  # fracción de pasos sin ninguna tecla


def buttons_to_masks(buttons: np.ndarray) -> np.ndarray:
    """(n, 5) botones 0/1 en el orden de BUTTONS → (n,) máscaras de bits."""
    return (buttons.astype(np.uint8) << np.arange(buttons.shape[1], dtype=np.uint8)).sum(1).astype(np.uint8)


def calibrate(mask_seqs: Iterable[np.ndarray]) -> PulseStats:
    """Mide largos de pulsación, transiciones y quietud en secuencias de máscaras (una por episodio)."""
    holds: dict[int, list[int]] = {}
    trans = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=np.int64)
    idle = total = 0
    for seq in mask_seqs:
        seq = np.asarray(seq)
        if not len(seq):
            continue
        idle, total = idle + int((seq == 0).sum()), total + len(seq)
        cuts = np.flatnonzero(np.diff(seq)) + 1
        starts = np.r_[0, cuts]
        lengths = np.diff(np.r_[starts, len(seq)])
        values = seq[starts]
        for v, n in zip(values.tolist(), lengths.tolist()):
            holds.setdefault(v, []).append(n)
        for a, b in zip(values[:-1].tolist(), values[1:].tolist()):
            trans[_INDEX[a], _INDEX[b]] += 1
    return PulseStats({k: np.array(v) for k, v in holds.items()}, trans, idle / total if total else 0.0)
