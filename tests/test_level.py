import pytest

from popwm.game.level import Level


@pytest.fixture(scope="module")
def level1(engine):
    from popwm.agents.cells import level_file

    return Level.from_bytes(level_file(engine, 1).read_bytes())


@pytest.mark.motor
def test_level1_inventory_matches_known_layout(level1):
    assert level1.start_room == 1 and level1.start_dir == -1
    assert [o for o in level1.objects if o.kind == "espada"] == [level1.Obj(15, 2, 2, "espada")]
    assert sorted(level1.guards) == [3, 21]
    assert sorted({o.room for o in level1.objects if o.kind == "pocion"}) == [5, 14, 17, 22]


@pytest.mark.motor
def test_every_plate_points_to_a_gate_or_exit(level1):
    kinds = {(o.room, o.row * 10 + o.col): o.kind for o in level1.objects}
    assert level1.plates  # el nivel 1 tiene placas
    for targets in level1.plates.values():
        for room, tile in targets:
            assert kinds.get((room, tile)) in ("reja", "puerta_salida_izq"), (room, tile)
    assert (8, 9) in level1.plates[(6, 2)]  # la placa de la sala 6 abre la reja de la sala 8


@pytest.mark.motor
def test_layout_places_linked_rooms_adjacent(level1):
    pos = level1.layout()
    assert pos[level1.start_room] == (0, 0)
    for room, (x, y) in pos.items():
        left, right, up, down = level1.links[room]
        if right in pos:
            assert pos[right] == (x + 1, y)
        if down in pos:
            assert pos[down] == (x, y + 1)
    assert len(set(pos.values())) == len(pos)  # dos salas no comparten casilla


def test_synthetic_level_parsing():
    data = bytearray(2305)
    data[2112], data[2114] = 1, 0  # sala inicial 1, mira a la derecha
    data[0 * 30 + 7] = 22  # espada en la sala 1, fila 0, columna 7
    data[1 * 30 + 12] = 0x20 | 11  # baldosa suelta (con el bit 5 de modificador) en la sala 2
    data[1952: 1952 + 8] = bytes([0, 2, 0, 0, 1, 0, 0, 0])  # 1 -> 2 a la derecha
    for r in range(24):
        data[2119 + r] = 30  # sin guardias
    lv = Level.from_bytes(bytes(data))
    assert lv.start_dir == 0
    assert Level.Obj(1, 0, 7, "espada") in lv.objects
    assert Level.Obj(2, 1, 2, "baldosa_suelta") in lv.objects
    assert lv.layout() == {1: (0, 0), 2: (1, 0)}
    assert lv.guards == {}
