"""Pruebas del agente genético (popwm.agents.genetico)."""
import numpy as np
import pytest

from popwm.actions import ACTIONS, mask_of
from popwm.agents import genetico as ga
from popwm.world import TILE_BYTES

LINKS = {  # sala → (izquierda, derecha, arriba, abajo); 1 → 2 → 3 (meta), 4 es un callejón al costado de 1
    1: (4, 2, 0, 0), 2: (1, 3, 0, 0), 3: (2, 0, 0, 0), 4: (0, 1, 0, 0),
}


def _valid(genes):
    return len(genes) >= 1 and all(0 <= a < len(ACTIONS) and 1 <= d <= ga.MAX_DURATION for a, d in genes)


def test_decode_largo_y_mascaras_validas():
    rng = np.random.default_rng(0)
    genes = ga.random_genome(rng, 20)
    assert _valid(genes) and len(genes) == 20
    masks = ga.decode(genes)
    assert masks.dtype == np.uint8 and len(masks) == sum(d for _, d in genes)
    validas = {mask_of(a) for a in ACTIONS}
    assert set(masks.tolist()) <= validas
    assert ga.decode([(12, 3), (0, 2)]).tolist() == [mask_of(ACTIONS[12])] * 3 + [0, 0]


def test_genes_iniciales_sesgados_a_acciones_utiles():
    rng = np.random.default_rng(1)
    acciones = [a for a, _ in ga.random_genome(rng, 5000)]
    cuenta = np.bincount(acciones, minlength=len(ACTIONS))
    assert cuenta.min() > 0  # las 18 acciones son posibles
    assert cuenta[12] > 2 * cuenta[0] and cuenta[6] > 2 * cuenta[0]  # correr pesa más que quedarse quieto


def test_mutacion_y_cruce_conservan_validez():
    rng = np.random.default_rng(2)
    a, b = ga.random_genome(rng, 30), ga.random_genome(rng, 10)
    for _ in range(300):
        m = ga.mutate(a, rng)
        c = ga.crossover(a, b, rng)
        assert _valid(m) and _valid(c) and len(m) <= ga.MAX_GENES
        a = m
    assert _valid(ga.mutate([(0, 1)], rng))  # un genoma de un gen no queda vacío


def test_split_corta_en_el_paso_exacto():
    genes = [(12, 5), (6, 4), (2, 3)]
    head, tail = ga.split(genes, 7)
    assert ga.decode(head).tolist() == ga.decode(genes)[:7].tolist()
    assert ga.decode(tail).tolist() == ga.decode(genes)[7:].tolist()
    assert _valid(head) and _valid(tail)


def test_distancias_y_progreso_monotono():
    mapa = ga.Mapa.from_links(LINKS, start=1, goal=3)
    assert mapa.dist == {3: 0, 2: 1, 1: 2, 4: 3}
    assert mapa.exits[1] == (1,) and mapa.exits[2] == (1,)  # hacia la meta se sale por la derecha
    p = mapa.progress
    assert p(4, 100, 55, False) < p(1, 60, 55, False) < p(1, 190, 55, False) < p(2, 60, 55, False)
    assert p(2, 190, 55, False) < p(3, 60, 55, False) < p(3, 60, 55, True)
    assert ga.fitness(p(2, 60, 55, False), 900) > ga.fitness(p(1, 190, 55, False), 10)  # salas mandan
    assert ga.fitness(100.0, 10) > ga.fitness(100.0, 20)  # desempate: menos pasos


def _juguete(prefix, suffixes, horizonte=400):
    """Aptitud sin motor: posición = (pasos a la derecha) − (pasos a la izquierda); progreso = máximo alcanzado."""
    der, izq = mask_of(ACTIONS[12]), mask_of(ACTIONS[6])
    out = []
    for s in suffixes:
        m = np.r_[prefix, s][:horizonte]
        pos = np.cumsum((m == der).astype(int) - (m == izq).astype(int))
        t = int(np.argmax(pos)) + 1
        best = float(pos[t - 1])
        out.append({"progress": best, "stage": int(best // 50), "t_best": t, "t_stage": t, "steps": len(m),
                    "done": best >= 300})
    return out


def test_evolucion_mejora_en_aptitud_de_juguete():
    rng = np.random.default_rng(3)
    log = []
    res = ga.evolve(_juguete, rng, pop_size=24, generations=40, n_genes=8, freeze_every=5,
                    on_generation=lambda rec, best: log.append(rec))
    curva = [r["best"] for r in log]
    assert curva[-1] > curva[0] + 50
    assert all(b >= a - 1e-9 for a, b in zip(curva, curva[1:])) or res["prefix_len"] > 0
    assert res["best"]["masks"].dtype == np.uint8 and len(res["best"]["masks"]) > 0
    assert res["evaluations"] == sum(r["evaluations"] for r in log)


@pytest.mark.motor
def test_simulacion_corta_en_el_motor(world_engine):
    mapa = ga.mapa_nivel(world_engine, 1)
    assert mapa.dist[15] == 0 and mapa.dist[1] == 7
    masks = ga.decode([(0, 10), (12, 20), (6, 10)])
    r = ga.simulate(world_engine, masks, mapa, level=1, seed=1)
    assert r["rooms"][0] == 1 and r["sword"] is False
    assert 1 <= r["steps"] <= len(masks)
    assert r["progress"] >= mapa.progress(1, 0, 0, False) - 1e-9
    assert 0 <= r["t_best"] <= r["steps"]
    r2 = ga.simulate(world_engine, masks, mapa, level=1, seed=1)
    assert r2 == r  # determinista


# ---------------------------------------------------------------- metas por etapas (nivel completo, pociones)

def test_macro_genes_golpe_y_avance():
    shift, der = mask_of(("shift",)), mask_of(("right",))
    assert ga.decode([(ga.GOLPE, 4)]).tolist() == [shift, 0, shift, 0]
    assert ga.decode([(ga.GOLPE + 1, 3), (12, 2)]).tolist() == [der, 0, der, der, der]
    rng = np.random.default_rng(5)
    g = ga.random_genome(rng, 3000, p=ga.MACRO_P)
    acciones = {a for a, _ in g}
    assert max(acciones) == len(ga.MACRO_P) - 1 and min(acciones) == 0
    for _ in range(200):
        g = ga.mutate(g[:40], rng, p=ga.MACRO_P)
        assert all(0 <= a < len(ga.MACRO_P) and 1 <= d <= ga.MAX_DURATION for a, d in g)
    validas = {mask_of(a) for a in ACTIONS}
    assert set(ga.decode(g).tolist()) <= validas
    genes = [(ga.GOLPE, 5), (12, 2), (ga.GOLPE + 2, 6)]
    for k in range(14):  # cortar un macro-gen en un paso impar no cambia la fase del patrón
        head, tail = ga.split(genes, k)
        assert np.r_[ga.decode(head), ga.decode(tail)].tolist() == ga.decode(genes).tolist()
        assert ga.decode(head).tolist() == ga.decode(genes)[:k].tolist()


def _toy_level():
    """Nivel de juguete: 4 ← 1 → 2 → 3. Espada en 3, guardia en 2, salida (placa y puerta) en 4, poción en 4."""
    from popwm.game.level import Level
    Obj = Level.Obj
    objs = [Obj(3, 2, 2, "espada"), Obj(4, 0, 0, "placa_abre"), Obj(4, 1, 3, "puerta_salida_izq"),
            Obj(4, 1, 4, "puerta_salida_der"), Obj(2, 2, 5, "pocion")]
    return Level(1, 0, LINKS, objs, {2: 17}, {})


def _frame(room, x=100, y=118, sword=0, guard_room=0, guard_hp=3, guard_alive=-1, door=0, end="playing",
           tiles=None, hp=3):
    from types import SimpleNamespace
    from popwm.world import World
    t = bytearray(tiles if tiles is not None else bytes(TILE_BYTES))
    t[720 + (4 - 1) * 30 + 13] = door
    w = World(sword, 3, guard_hp, 3, guard_room, 120, 118, 0, guard_alive, 0, 0, 0, 60, 0, -1, bytes(t))
    return SimpleNamespace(state=(1, room, x, y, 0, hp, 0, 0), world=w, end=end)


def test_meta_nivel_etapas_en_orden():
    meta = ga.MetaNivel.from_level(_toy_level())
    assert meta.guard_room == 2 and meta.exit_room == 4
    seq = [_frame(1), _frame(3, x=90, y=181),                         # etapa 0: hacia la espada
           _frame(3, sword=1), _frame(2, sword=1),                     # etapa 1: espada, ir al guardia
           _frame(2, sword=1, guard_room=2, guard_hp=2),               # le quita 1 de vida
           _frame(2, sword=1, guard_room=2, guard_hp=0, guard_alive=0),  # guardia muerto: etapa 2
           _frame(1, sword=1), _frame(4, sword=1),                     # hacia la salida
           _frame(4, sword=1, door=5),                                 # etapa 3: la puerta se abre
           _frame(4, sword=1, door=43, end="level_complete")]          # etapa 4: nivel completo
    tr = meta.tracker()
    out = [tr.observe(f) for f in seq]
    prog = [p for p, _, _ in out]
    assert all(b > a for a, b in zip(prog, prog[1:])), prog
    assert [int(p // 1000) for p in prog] == [0, 0, 1, 1, 1, 2, 2, 2, 3, 4]
    assert out[-1][2] is True and not any(d for _, _, d in out[:-1])
    assert out[4][1] > out[3][1]  # golpe al guardia = etapa gruesa nueva (se puede congelar ahí)
    assert tr.info()["etapa"] == 4


def test_meta_pociones_beber_salir_y_volver():
    lv = _toy_level()
    meta = ga.MetaPociones.from_level(lv)
    slot = (2 - 1) * 30 + 2 * 10 + 5
    full = bytearray(TILE_BYTES)
    full[slot] = 10
    empty = bytearray(full)
    empty[slot] = 1
    tr = meta.tracker()
    seq = [_frame(1, tiles=full), _frame(2, x=60, tiles=full), _frame(2, x=128, y=181, tiles=full),
           _frame(2, x=128, y=181, tiles=empty),  # bebió: +300
           _frame(1, tiles=empty), _frame(2, tiles=empty),  # salió y volvió: +200
           _frame(1, tiles=empty), _frame(2, tiles=empty)]  # volver otra vez no suma
    out = [tr.observe(f) for f in seq]
    prog = [p for p, _, _ in out]
    assert prog[3] >= prog[2] + 250 and prog[5] >= prog[3] + 150
    assert out[-1][0] < prog[5] + 200 and out[-1][2] is True  # una sola poción: bebida y re-visitada
    assert tr.info()["bebidas"] == 1 and tr.info()["regresos"] == 1


def test_enlaces_bloqueados_por_rejas():
    meta = ga.MetaPociones.from_level(_toy_level(), blocked={(1, 2)})
    assert meta.links[1] == (4, 0, 0, 0) and meta.links[2] == (1, 3, 0, 0)  # solo se quita 1 → 2
    assert ga.room_distances(meta.links, (2,))[0].get(1) is None


@pytest.mark.motor
def test_metas_del_nivel_1_en_el_motor(world_engine):
    nivel = ga.meta_nivel(world_engine)
    assert nivel.guard_room == 3 and nivel.exit_room == 9
    poc = ga.meta_pociones(world_engine)
    assert sorted(r for r, _, _ in poc.potions) == [5, 14, 17, 22]
    assert poc.links[1][0] == 0 and nivel.guardia.dist[1] == 2  # la reja 5|1 se cierra al entrar: 1 → 5 no cuenta
    masks = ga.decode([(0, 10), (12, 20)])
    for meta in (nivel, poc):
        r = ga.simulate(world_engine, masks, meta, level=1, seed=1)
        assert r["rooms"][0] == 1 and r["steps"] >= 1 and "label" in r and r["progress"] >= 0


# ---------------------------------------------------------------- meta «salida» (cualquier nivel 1–14)

def _toy_salida(start_sword=True, plate_to_door=True):
    """4 ← 1 → 2 → 3. Puerta de entrada en 1 (sala inicial), puertas en 2 y 4; una placa de la 3 abre la de la 4."""
    from popwm.game.level import Level
    Obj = Level.Obj
    objs = [Obj(1, 1, 3, "puerta_salida_izq"), Obj(1, 1, 4, "puerta_salida_der"),
            Obj(2, 1, 3, "puerta_salida_izq"), Obj(2, 1, 4, "puerta_salida_der"),
            Obj(4, 1, 3, "puerta_salida_izq"), Obj(4, 1, 4, "puerta_salida_der"), Obj(3, 0, 0, "placa_abre")]
    if not start_sword:
        objs.append(Obj(3, 2, 2, "espada"))
    plates = {(3, 0): [(4, 13)]} if plate_to_door else {}
    return Level(1, 0, LINKS, objs, {2: 17}, plates)


def test_salida_es_la_puerta_que_abre_una_placa():
    lv = _toy_salida()
    assert ga.exit_of(lv, 2)[:2] == (4, "puerta")  # la de la 4 la abre una placa; la de la 1 es la de entrada
    sin_placa = _toy_salida(plate_to_door=False)
    assert ga.exit_of(sin_placa, 2)[0] in (2, 4)  # sin placas: cualquier puerta que no sea la de entrada
    assert ga.exit_of(sin_placa, 2)[0] != 1
    assert ga.exit_of(lv, 6)[:2] == (1, "caida")  # nivel 6: se sale cayendo por el piso de la sala 1
    assert ga.exit_of(lv, 12)[:2] == (23, "sala")  # nivel 12: salida corriendo al entrar a la sala 23
    assert ga.exit_of(lv, 14)[:2] == (5, "victoria")  # nivel 14: la princesa en la sala 5


def test_meta_salida_monotona_y_morir_no_resta():
    meta = ga.MetaSalida.from_level(_toy_salida(start_sword=False), level=2)
    assert meta.exit_room == 4 and meta.sword_room == 3
    assert meta.plate_room == 3 and meta.plate_xy == (ga.X0 + 7, ga.Y0)  # la placa 3·c0 f0 abre la puerta de la 4
    seq = [_frame(1), _frame(1, x=190), _frame(2), _frame(2, x=190), _frame(3), _frame(3, x=90, y=181),
           _frame(3, sword=1, x=90, y=181), _frame(3, sword=1, x=70, y=55),  # espada; hacia la placa
           _frame(3, sword=1, x=70, y=55, door=20),  # pisa la placa: la puerta 4·c3 f1 empieza a abrirse
           _frame(2, sword=1, door=20), _frame(1, sword=1, door=20), _frame(4, sword=1, x=190, door=20),
           _frame(4, sword=1, x=110, door=20), _frame(4, sword=1, x=110, door=43),
           _frame(4, sword=1, door=43, end="level_complete")]
    tr = meta.tracker()
    out = [tr.observe(f) for f in seq]
    prog = [p for p, _, _ in out]
    assert all(b > a for a, b in zip(prog, prog[1:])), prog
    assert prog[6] >= 1000 > prog[5] and prog[8] >= 2000 > prog[7] and prog[-1] >= 5000 > prog[-2]
    assert out[-1][2] is True and not any(d for _, _, d in out[:-1])
    stages = [s for _, s, _ in out]
    assert all(b >= a for a, b in zip(stages, stages[1:])) and stages[11] > stages[10]  # sala nueva = hito
    assert stages[8] > stages[7]  # abrir la puerta = hito
    info = tr.info()
    assert info["salas_faltan"] == 0 and info["sala_salida"] == 4 and info["espada"] is True
    # morir después de avanzar no castiga: el agente se queda con el máximo de la trayectoria
    tr2 = meta.tracker()
    p2 = [tr2.observe(f)[0] for f in seq[:10] + [_frame(2, sword=1, hp=0, door=20)]]
    assert max(p2) == max(prog[:10])


def test_meta_salida_sin_espada_que_buscar():
    meta = ga.MetaSalida.from_level(_toy_salida(start_sword=True, plate_to_door=False), level=2)
    assert meta.sword_room == 0 and meta.plate_room == 0  # sin placa que abra la puerta: sin etapa «placa»
    tr = meta.tracker()
    p1, s1, _ = tr.observe(_frame(1, sword=1))
    p2, s2, _ = tr.observe(_frame(meta.exit_room, sword=1))  # sin placa la salida es la puerta de la 2
    assert p2 > p1 and s2 > s1 and 1000 <= p1 < 2000  # la espada ya está: cuenta como etapa cumplida


@pytest.mark.motor
def test_salas_de_salida_de_los_14_niveles(world_engine):
    esperado = {1: 9, 2: 23, 3: 6, 4: 24, 5: 18, 6: 1, 7: 3, 8: 3, 9: 5, 10: 8, 11: 24, 12: 23, 13: 3, 14: 5}
    for level, room in esperado.items():
        meta = ga.meta_salida(world_engine, level)
        assert meta.exit_room == room, level
        assert meta.d0 is not None and meta.d0 >= 0, level  # la salida es alcanzable por los enlaces
    assert ga.meta_salida(world_engine, 13, mejoras=True).kill_room == 1  # Jaffar: su muerte abre la puerta


@pytest.mark.motor
def test_humo_salida_nivel_2(world_engine):
    meta = ga.meta_salida(world_engine, 2)
    masks = ga.decode([(0, 10), (12, 30), (6, 20), (14, 10)])
    r = ga.simulate(world_engine, masks, meta, level=2, seed=1)
    assert r["rooms"][0] == 5 and r["steps"] >= 1 and r["progress"] >= 1000  # en el nivel 2 ya tiene la espada
    assert r["sala_salida"] == 23 and r["salas_faltan"] is not None
    assert ga.simulate(world_engine, masks, meta, level=2, seed=1) == r


# ---------------------------------------------------------------- meta «salida», segunda ronda (--mejoras)

def test_mejoras_placa_baldosa_y_evento():
    meta = ga.MetaSalida.from_level(_toy_salida(), level=2, mejoras=True)
    assert meta.plate_room == 3 and meta.kill_room == 0
    tr = meta.tracker()
    lejos, cerca, encima = (tr.observe(_frame(3, sword=1, x=x, y=55))[0] for x in (190, 120, 65))
    assert lejos < cerca < encima
    viejo = ga.MetaSalida.from_level(_toy_salida(), level=2).tracker()
    assert encima - lejos > viejo.observe(_frame(3, sword=1, x=65, y=55))[0] - viejo.observe(
        _frame(3, sword=1, x=190, y=55))[0]  # la baldosa de la placa pesa más que antes
    pisada = tr.observe(_frame(3, sword=1, x=65, y=55, door=1))[0]  # la puerta empieza a subir: placa pisada
    assert pisada >= 2000 > encima  # etapa nueva: +1000 sobre cualquier punto antes de pisarla


def test_mejoras_nivel_13_matar_al_guardia_abre_la_puerta():
    meta = ga.MetaSalida.from_level(_toy_salida(), level=13, mejoras=True)
    assert meta.kill_room == 2 and meta.plate_room == 0  # en el 13 la puerta la abre la muerte de Jaffar
    tr = meta.tracker()
    seq = [_frame(1, sword=1), _frame(2, sword=1, x=60), _frame(2, sword=1, x=110, guard_room=2),
           _frame(2, sword=1, x=110, guard_room=2, guard_hp=2),
           _frame(2, sword=1, x=110, guard_room=2, guard_hp=0, guard_alive=0),  # muerto: etapa nueva
           _frame(1, sword=1, guard_alive=0), _frame(4, sword=1, guard_alive=0),
           _frame(4, sword=1, guard_alive=0, end="level_complete")]
    out = [tr.observe(f) for f in seq]
    prog = [p for p, _, _ in out]
    assert all(b > a for a, b in zip(prog, prog[1:])), prog
    assert prog[4] >= 2000 > prog[3] and out[3][1] > out[2][1]  # cada golpe es un hito
    assert ga.MetaSalida.from_level(_toy_salida(), level=13).kill_room == 0  # sin --mejoras: igual que antes


def test_mejoras_no_congelar_si_lo_mata_un_guardia():
    r = {"steps": 100, "died": True, "safe_tail": ga.SAFE_GUARD}
    assert not ga._safe(r, 50, ga.SAFE_STEPS) and ga._safe(r, 40, ga.SAFE_STEPS)
    r = {"steps": 100, "died": True, "safe_tail": ga.SAFE_STEPS}
    assert ga._safe(r, 50, ga.SAFE_STEPS)
    assert ga._safe({"steps": 100, "died": True}, 50, ga.SAFE_STEPS)  # registros viejos: como antes


def test_descongelar_si_se_estanca():
    def tope(prefix, suffixes):  # como el juguete, pero el progreso se traba en 120: callejón sin salida
        return [dict(r, progress=min(r["progress"], 120.0), stage=min(r["stage"], 2), died=False)
                for r in _juguete(prefix, suffixes)]

    log = []
    res = ga.evolve(tope, np.random.default_rng(4), pop_size=16, generations=60, n_genes=8, freeze_every=3,
                    unfreeze_after=5, on_generation=lambda rec, best: log.append(rec))
    largos = [r["prefix_len"] for r in log]
    assert any(b < a for a, b in zip(largos, largos[1:]))  # volvió a un prefijo anterior
    assert any(r.get("backtrack") for r in log) and res["backtracks"] >= 1
    sin = ga.evolve(tope, np.random.default_rng(4), pop_size=16, generations=60, n_genes=8, freeze_every=3)
    assert sin["backtracks"] == 0
