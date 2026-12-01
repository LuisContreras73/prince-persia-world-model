import numpy as np
import pytest

from popwm.actions import ACTIONS, State
from popwm.agents.behaviors import BEHAVIORS, BoundaryOscillation
from popwm.agents.profiles import PROFILES

PROFILE_NAMES = {"novato", "normal", "explorador", "experto", "troll"}


def _state(room=1, sword=0, direction=0):
    return State(1, room, 120, 118, direction, 3, 1, sword)


@pytest.mark.parametrize("name", sorted(BEHAVIORS))
def test_every_behavior_emits_valid_intents_and_terminates(name):
    rng = np.random.default_rng(0)
    state = _state(sword=2)
    behavior = BEHAVIORS[name](rng, state)
    for _ in range(500):
        intent = behavior.next_intent(state)
        if intent is None:
            break
        action, steps = intent
        assert action in ACTIONS, (name, action)
        assert isinstance(steps, int) and steps >= 1
    else:
        pytest.fail(f"{name} no terminó en 500 intenciones")


def test_boundary_oscillation_reverses_on_room_change():
    b = BoundaryOscillation(np.random.default_rng(1), _state(), direction="right")
    assert b.next_intent(_state(room=1))[0] == ("right",)
    assert b.next_intent(_state(room=1))[0] == ("right",)
    assert b.next_intent(_state(room=2))[0] == ("left",)  # cruzó: da la vuelta
    assert b.next_intent(_state(room=1))[0] == ("right",)  # volvió: da la vuelta otra vez


def test_boundary_oscillation_stops_after_crossings():
    b = BoundaryOscillation(np.random.default_rng(2), _state(), direction="right", crossings=2)
    rooms = iter([1, 2, 1, 2, 1])
    intents = [b.next_intent(_state(room=next(rooms, 1))) for _ in range(5)]
    assert intents[-1] is None


def test_profiles_weights_sum_positive_and_known_behaviors():
    assert set(PROFILES) == PROFILE_NAMES
    for profile in PROFILES.values():
        assert set(profile.weights) <= set(BEHAVIORS), profile.name
        assert sum(profile.weights.values()) > 0
        assert set(profile.params) <= set(BEHAVIORS)


def test_fight_only_with_sword_drawn():
    for profile in PROFILES.values():
        rng = np.random.default_rng(3)
        sheathed = {type(profile.pick(rng, _state(sword=0))).__name__ for _ in range(300)}
        assert "Fight" not in sheathed, profile.name
        if profile.weights.get("Fight", 0) > 0:
            drawn = {type(profile.pick(rng, _state(sword=2))).__name__ for _ in range(300)}
            assert "Fight" in drawn, profile.name


def test_spam_behaviors_are_exact_and_alternate_every_step():
    """Revisión #1: las ráfagas deben llegar al motor tal cual (sin reacción ni variación)."""
    from popwm.agents.pulse import Pulse, PulseParams

    rng = np.random.default_rng(8)
    b = BEHAVIORS["TurnSpam"](rng, _state())
    assert b.exact
    pulse = Pulse(PulseParams(reaction=(0, 3), hold_jitter=2, slip_prob=0.5), rng)
    keys = []
    while (intent := b.next_intent(_state())) is not None:
        keys += pulse.render(*intent, exact=b.exact)
    assert all(a != b_ for a, b_ in zip(keys, keys[1:]))  # cambia en cada paso
    assert all(BEHAVIORS[n].exact for n in ("TurnSpam", "CrouchSpam", "JumpSpam", "Mash"))
    assert not BEHAVIORS["Walk"].exact


def test_long_profiles_fit_their_longest_behaviors():
    """Revisión #1: la quietud larga del troll (hasta 720 pasos) debe caber en su episodio."""
    troll = PROFILES["troll"]
    assert troll.episode_steps and troll.episode_steps >= troll.params["Idle"]["steps"][1] * 2
    assert PROFILES["explorador"].episode_steps >= 600  # vueltas a salas: episodios más largos


def test_pick_deterministic_with_seed():
    def run(seed):
        rng = np.random.default_rng(seed)
        return [type(PROFILES["troll"].pick(rng, _state())).__name__ for _ in range(50)]

    assert run(5) == run(5)
