import numpy as np

from popwm.actions import ACTIONS, mask_of
from popwm.agents.pulse import GAP_MAX, Pulse, PulseParams, buttons_to_masks, calibrate

R, L, IDLE = ("right",), ("left",), ()


def test_render_only_valid_actions():
    rng = np.random.default_rng(0)
    pulse = Pulse(PulseParams(slip_prob=0.5, gap_prob=0.5), rng)
    for a in ACTIONS:
        for step_action in pulse.render(a, 5):
            assert step_action in ACTIONS


def test_render_deterministic_with_seed():
    def run(seed):
        p = Pulse(PulseParams(), np.random.default_rng(seed))
        return [p.render(a, 4) for a in ACTIONS]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_mean_duration_close_to_requested():
    rng = np.random.default_rng(1)
    pulse = Pulse(PulseParams(slip_prob=0.0), rng)
    counts = []
    for _ in range(1000):
        pulse.last = IDLE
        counts.append(sum(a == R for a in pulse.render(R, 6)))
    assert 5 <= np.mean(counts) <= 7


def test_render_length_is_bounded():
    p = PulseParams()
    pulse = Pulse(p, np.random.default_rng(2))
    for steps in (1, 3, 10):
        for _ in range(300):
            n = len(pulse.render(R, steps))
            assert 1 <= n <= p.reaction[1] + steps + p.hold_jitter + GAP_MAX


def test_zero_noise_is_exact():
    exact = PulseParams(reaction=(0, 0), hold_jitter=0, slip_prob=0.0, gap_prob=0.0)
    pulse = Pulse(exact, np.random.default_rng(3))
    assert pulse.render(R, 6) == [R] * 6
    assert pulse.render(("left", "up"), 2) == [("left", "up")] * 2


def test_reaction_keeps_previous_action():
    p = PulseParams(reaction=(2, 2), hold_jitter=0, slip_prob=0.0, gap_prob=0.0)
    pulse = Pulse(p, np.random.default_rng(4))
    pulse.render(R, 3)
    assert pulse.render(L, 2) == [R, R, L, L]


def test_idle_never_slips():
    """Revisión #1: quedarse quieto debe ser quieto (los deslices no aplican a ())."""
    pulse = Pulse(PulseParams(slip_prob=1.0, gap_prob=0.0, reaction=(0, 0), hold_jitter=0), np.random.default_rng(5))
    assert pulse.render((), 500) == [()] * 500


def test_slips_only_add_shift_or_up_never_reverse_direction():
    """Revisión #1: un desliz no puede convertir 'derecha' en 'izquierda' (izquierda gana en el motor)."""
    pulse = Pulse(PulseParams(slip_prob=1.0, gap_prob=0.0, reaction=(0, 0), hold_jitter=0), np.random.default_rng(6))
    for a in (R, L, ("right", "down")):
        for out in pulse.render(a, 300):
            horizontal = {"left", "right"} & set(out)
            assert horizontal == {"left", "right"} & set(a), (a, out)
            assert set(out) - set(a) <= {"shift", "up"}


def test_exact_render_ignores_noise():
    pulse = Pulse(PulseParams(reaction=(3, 3), hold_jitter=2, slip_prob=1.0, gap_prob=1.0), np.random.default_rng(7))
    pulse.render(R, 2)
    assert pulse.render(L, 1, exact=True) == [L]
    assert pulse.render(R, 3, exact=True) == [R, R, R]


def test_calibrate_exact_run_lengths():
    seq = np.array([mask_of(R)] * 3 + [0] * 2 + [mask_of(L)], dtype=np.uint8)
    stats = calibrate([seq])
    assert stats.hold_hist[mask_of(R)].tolist() == [3]
    assert stats.hold_hist[0].tolist() == [2]
    assert stats.hold_hist[mask_of(L)].tolist() == [1]
    i_r, i_idle, i_l = ACTIONS.index(R), ACTIONS.index(IDLE), ACTIONS.index(L)
    assert stats.transitions[i_r, i_idle] == 1 and stats.transitions[i_idle, i_l] == 1
    assert stats.transitions.sum() == 2
    assert abs(stats.idle_fraction - 2 / 6) < 1e-9


def test_buttons_to_masks_matches_bit_order():
    buttons = np.array([[0, 1, 1, 0, 0], [1, 0, 0, 0, 1], [0, 0, 0, 0, 0]], dtype=np.uint8)
    assert buttons_to_masks(buttons).tolist() == [mask_of(("right", "up")), mask_of(("left", "shift")), 0]
