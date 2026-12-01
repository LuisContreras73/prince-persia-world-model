"""Capa 3: perfiles de jugador = mezcla de conductas + parámetros de pulso.

Los pesos siguen la tabla de experimentos/datos_y_agentes.md. Son valores iniciales: se recalibran con
las grabaciones humanas (pulso) y con las métricas de cobertura del control de calidad.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from popwm.actions import State
from popwm.agents.behaviors import BEHAVIORS, Behavior
from popwm.agents.pulse import PulseParams


@dataclass(frozen=True)
class Profile:
    name: str
    pulse: PulseParams
    weights: dict[str, float]
    params: dict[str, dict] = field(default_factory=dict)  # parámetros por conducta
    episode_steps: int | None = None  # largo de episodio propio (None = el del generador)

    def pick(self, rng: np.random.Generator, state: State) -> Behavior:
        names = [n for n in self.weights if n != "Fight" or state.sword == 2]
        w = np.array([self.weights[n] for n in names], dtype=float)
        name = names[rng.choice(len(names), p=w / w.sum())]
        return BEHAVIORS[name](rng, state, **self.params.get(name, {}))


PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("novato", PulseParams(reaction=(1, 4), hold_jitter=2, slip_prob=0.08, gap_prob=0.2, gap_mean=3.0), {
        "Mash": 0.18, "RandomHold": 0.14, "Walk": 0.14, "WallBump": 0.08, "JumpSpam": 0.07, "StandingJump": 0.08,
        "RunningJump": 0.03, "JumpUp": 0.06, "Idle": 0.08, "Descend": 0.05, "TurnSpam": 0.03, "CarefulStep": 0.02,
        "HangDrop": 0.02, "Fight": 0.25}),
    Profile("normal", PulseParams(), {
        "Walk": 0.24, "RunningJump": 0.1, "StandingJump": 0.08, "JumpUp": 0.1, "Climb": 0.06, "Descend": 0.08,
        "CarefulStep": 0.1, "HangDrop": 0.05, "Idle": 0.05, "RandomHold": 0.08, "BoundaryOscillation": 0.03,
        "Fight": 0.5}),
    Profile("explorador", PulseParams(), {
        "Walk": 0.24, "BoundaryOscillation": 0.12, "JumpUp": 0.1, "Climb": 0.08, "Descend": 0.1, "CarefulStep": 0.1,
        "RunningJump": 0.08, "HangDrop": 0.07, "Idle": 0.04, "RandomHold": 0.06, "Fight": 0.4},
        episode_steps=600),  # episodios largos: ir, cambiar algo y volver
    Profile("experto", PulseParams(reaction=(0, 1), hold_jitter=0, slip_prob=0.01, gap_prob=0.03), {
        "RunningJump": 0.2, "Walk": 0.2, "CarefulStep": 0.12, "JumpUp": 0.1, "Climb": 0.1, "HangDrop": 0.1,
        "Descend": 0.08, "StandingJump": 0.05, "Idle": 0.02, "Fight": 0.8}),
    Profile("troll", PulseParams(reaction=(0, 3), hold_jitter=2, slip_prob=0.1, gap_prob=0.15), {
        "BoundaryOscillation": 0.15, "TurnSpam": 0.12, "CrouchSpam": 0.1, "JumpSpam": 0.1, "WallBump": 0.12,
        "Idle": 0.12, "Mash": 0.12, "RandomHold": 0.07, "Descend": 0.05, "HangDrop": 0.05, "Fight": 0.3},
        params={"Idle": {"steps": (20, 720)}, "BoundaryOscillation": {"crossings": 8, "max_steps": 600}},
        episode_steps=1500),  # cabe una quietud de 1 minuto (720 pasos) dentro del episodio
)}
