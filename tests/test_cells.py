import pytest

from popwm.actions import State
from popwm.agents.cells import LEVEL_BYTES, ROOM_LINKS, START_ROOM, cell_of, level_file, reachable_rooms


def _state(x=100, y=118, room=1, sword=0, level=1):
    return State(level, room, x, y, 0, 3, 1, sword)


def test_cell_rows_for_floors():
    assert [cell_of(_state(y=y))[2] for y in (55, 118, 181)] == [0, 1, 2]
    assert cell_of(_state(y=31))[2] == 0 and cell_of(_state(y=208))[2] == 2


def test_cell_columns_clip():
    assert cell_of(_state(x=58))[3] == 0
    assert cell_of(_state(x=199))[3] == 9
    assert cell_of(_state(x=10))[3] == 0 and cell_of(_state(x=300))[3] == 9


def test_cell_includes_level_room_and_sword():
    assert cell_of(_state(room=6, sword=2, level=3)) == (3, 6, 1, 3, 1)
    assert cell_of(_state(sword=1))[4] == 0


def test_cell_with_world_adds_sword_and_open_gates():
    from popwm.world import TILE_BYTES, World

    tiles = bytearray(TILE_BYTES)
    tiles[720 + (7 - 1) * 30 + 9] = 188  # reja de la sala 7 (baldosa 9) abierta
    w = World(1, 3, 0, 0, 0, 0, 0, 86, 0, 0, 0, 2, 60, 700, -1, bytes(tiles))
    gates = [(5, 5), (5, 9), (7, 9), (8, 9), (12, 9)]
    cell = cell_of(_state(), world=w, gates=gates)
    assert cell[:5] == cell_of(_state()) and cell[5:] == (1, 0b00100)


def test_reachable_synthetic():
    data = bytearray(LEVEL_BYTES)
    data[START_ROOM] = 1

    def link(room, left=0, right=0, up=0, down=0):
        data[ROOM_LINKS + (room - 1) * 4: ROOM_LINKS + room * 4] = bytes([left, right, up, down])

    link(1, right=2)
    link(2, left=1, down=3)
    link(3, up=2)
    link(4, left=5)  # aislada del inicio
    assert reachable_rooms(bytes(data)) == {1, 2, 3}


@pytest.mark.motor
def test_reachable_level1_contains_observed_rooms(engine):
    rooms = reachable_rooms(level_file(engine, 1).read_bytes())
    assert {1, 2, 3, 6} <= rooms
    assert rooms <= set(range(1, 25))
