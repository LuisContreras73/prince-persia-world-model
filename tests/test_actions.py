from sdlpop_recorder.engine import action_mask

from popwm.actions import ACTIONS, State, action_of, mask_of


def test_18_unique_valid_actions():
    assert len(ACTIONS) == 18
    assert len(set(ACTIONS)) == 18
    assert ACTIONS[0] == ()
    for a in ACTIONS:
        assert not ({"left", "right"} <= set(a))
        assert not ({"up", "down"} <= set(a))


def test_mask_matches_engine_rule():
    for a in ACTIONS:
        assert mask_of(a) == action_mask(a)
    # Combinaciones opuestas: el motor da prioridad a izquierda y a arriba.
    assert mask_of(("left", "right")) == action_mask(("left", "right")) == mask_of(("left",))
    assert mask_of(("up", "down", "shift")) == mask_of(("up", "shift"))


def test_action_of_inverts_mask():
    for a in ACTIONS:
        assert action_of(mask_of(a)) == a
    assert {mask_of(a) for a in ACTIONS} == {action_mask(a) for a in ACTIONS}


def test_state_from_tuple():
    s = State(*(1, 2, 100, 118, 0, 3, 15, 0))
    assert s.room == 2 and s.y == 118 and s.sword == 0
