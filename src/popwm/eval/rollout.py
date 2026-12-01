"""Banco de rollout: el modelo juega en lazo cerrado con las teclas grabadas y se compara con el motor.

- El modelo arranca con L cuadros reales y luego se alimenta de sus propios cuadros (como al jugar).
- Máscara de azar: se re-simula la misma secuencia con la semilla s+1. Los píxeles donde el motor
  cambia con la semilla (antorchas, azar del guardia) no cuentan, porque ningún modelo puede acertarlos.
  El PSNR del motor s contra s+1 es el «piso».
- Línea base «copia»: repetir el último cuadro. Un modelo que no la supera no aprendió dinámica.

Uso:  python -m popwm.eval.rollout --ckpt ultimo.pt --registros DIR --engine MOTOR --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np

from popwm.train.data import load_pool, simulate

StepFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
CAP = 100.0
STATE_KINDS = ("espada", "reja", "baldosa", "pocion", "sala", "cruce", "g_x")  # tipos de variable con acierto propio


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """PSNR en dB entre cuadros uint8 [H,W,3]; `mask` [H,W] elige los píxeles que cuentan. Tope: 100."""
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        if not mask.any():
            return CAP
        d = d[mask]
    mse = float(d.mean())
    return CAP if mse == 0 else min(CAP, 10 * np.log10(255.0 ** 2 / mse))


def copy_step_fn() -> StepFn:
    return lambda ctx, actions: ctx[-1]


def model_step_fn(net, steps: int, device: str, state_names=None, links=None) -> StepFn:
    """Paso del modelo: (contexto uint8 [L,H,W,3], teclas [K]) → cuadro uint8 [H,W,3].

    Con estado del mundo (net.cfg.state_classes), la función arrastra su propia predicción como en el juego:
    `step.last_state` (int64 [V]) es la condición del próximo paso y se reemplaza por el estado predicho;
    `step.reset_state(s)` la fija (None = todo desconocido, −1). Sin estado no tiene esos atributos.
    Con canal del príncipe (net.cfg.kid_channel), `step.state_names` (los nombres de las V variables; se
    pueden fijar después) da la caja de la pose actual para el primer paso de Euler y la de la pose predicha
    para los siguientes (popwm.model.flow.sample); sin nombres, la máscara va en ceros.
    Con estado completo («cruce» en los nombres) y `step.links` (tabla de vecinos del nivel; se puede fijar
    después), la sala predicha sale de la tabla (popwm.model.state.room_fix), no de la cabeza.
    """
    import torch

    from popwm.model import flow
    from popwm.model.flow import to_float, to_uint8
    from popwm.model.state import room_fix

    net = net.to(device).eval()
    V = len(net.cfg.state_classes)
    kid_channel = bool(getattr(net.cfg, "kid_channel", False))

    def step(ctx: np.ndarray, actions: np.ndarray) -> np.ndarray:
        c = to_float(torch.as_tensor(ctx[None]).to(device))
        a = torch.as_tensor(actions[None], dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            if not V:
                x = flow.sample(net, c, a, steps=steps)
            else:
                s = torch.as_tensor(step.last_state[None], dtype=torch.long, device=device)
                kw = {}
                if kid_channel and step.state_names is not None:
                    kw = {"state_names": step.state_names,
                          "kid_mask_init": flow._kid_mask_from_state(s, step.state_names, *c.shape[-2:])}
                if step.state_names is not None and step.links is not None:
                    kw["fix_state"] = room_fix(step.state_names, step.links)
                x, nxt = flow.sample(net, c, a, steps=steps, state=s, return_state=True, **kw)
                step.last_state = nxt[0].cpu().numpy().astype(np.int64)
        return to_uint8(x)[0].cpu().numpy()

    if V:
        step.state_names = tuple(state_names) if state_names is not None else None
        step.links = tuple(map(tuple, links)) if links is not None else None

        def reset_state(state: np.ndarray | None) -> None:
            s = np.full(V, -1, np.int64) if state is None else np.array(state, np.int64)
            if s.shape != (V,):
                raise ValueError(f"estado de largo {s.shape} ≠ ({V},) de la red")
            step.last_state = s

        step.reset_state = reset_state
        reset_state(None)
    return step


def rollout_vs_engine(step_fn: StepFn, engine: Path, logs: dict, i: int, horizon: int, L: int = 4,
                      K: int = 8) -> dict:
    """Rollout de `horizon` pasos desde el cuadro start+L. Si el episodio no alcanza, devuelve curvas vacías y
    `model`/`engine` de forma (0, H, W, 3).

    Con un paso con estado del mundo (`step_fn.reset_state`), lo arranca con el estado VERDADERO del cuadro
    j0−1 y, si el episodio tiene mundo, agrega por paso `estado_acierto` (fracción de las V variables iguales
    al estado del motor en el cuadro j) y `estado_por_tipo` (lo mismo por tipo de variable: STATE_KINDS).
    """
    traj = simulate(engine, logs, i)
    alt_logs = dict(logs, seed=logs["seed"].copy())
    alt_logs["seed"][i] += 1
    alt = simulate(engine, alt_logs, i, verify=False)
    j0 = traj.start + L
    ctx = list(traj.frames[j0 - L:j0])
    out = {"psnr": [], "piso": [], "excluido": [], "model": [], "engine": []}
    true = None
    if hasattr(step_fn, "reset_state"):
        if traj.world is not None and traj.tiles is not None:
            from popwm.model.state import extract_states, level_state_spec, spec_for

            V = len(getattr(step_fn, "last_state", ()))
            spec = spec_for(engine, int(logs["level"][i]), V) if V else level_state_spec(engine, int(logs["level"][i]))
            if hasattr(step_fn, "state_names"):
                step_fn.state_names = spec.names  # el canal del príncipe saca su caja de la pose del estado
                step_fn.links = spec.links  # estado completo: la sala nueva sale de la tabla de vecinos
            true = extract_states(spec, traj.world, traj.tiles, traj.aux)  # acumula «guardia muerto»
            kinds = np.asarray(spec.kinds)
            sel = {k: kinds == k for k in STATE_KINDS if k in spec.kinds}
            out["estado_acierto"], out["estado_por_tipo"] = [], {k: [] for k in sel}
        step_fn.reset_state(true[j0 - 1] if true is not None else None)  # sin mundo: estado desconocido
    for j in range(j0, min(j0 + horizon, len(traj.frames))):
        act_idx = np.arange(j - K, j)
        actions = np.where(act_idx >= 0, traj.actions[np.clip(act_idx, 0, None)], 0).astype(np.int64)
        pred = np.asarray(step_fn(np.stack(ctx), actions), np.uint8)
        real = traj.frames[j]
        mask = (real == alt.frames[j]).all(-1) if j < len(alt.frames) else np.ones(real.shape[:2], bool)
        out["psnr"].append(psnr(pred, real, mask))
        out["piso"].append(psnr(real, alt.frames[j]) if j < len(alt.frames) else CAP)
        out["excluido"].append(float(1 - mask.mean()))
        out["model"].append(pred)
        out["engine"].append(real)
        if true is not None:
            hit = np.asarray(step_fn.last_state) == true[j]
            out["estado_acierto"].append(float(hit.mean()))
            for k, m in sel.items():
                out["estado_por_tipo"][k].append(float(hit[m].mean()))
        ctx = ctx[1:] + [pred]
    empty = np.zeros((0, *traj.frames.shape[1:]), np.uint8)
    out["model"] = np.stack(out["model"]) if out["model"] else empty
    out["engine"] = np.stack(out["engine"]) if out["engine"] else empty.copy()
    return out


def _at(curves: list[list[float]], horizons: list[int]) -> dict:
    res = {}
    for h in horizons:
        vals = [c[h - 1] for c in curves if len(c) >= h]
        res[str(h)] = float(np.mean(vals)) if vals else None
    return res


def _gif(left: np.ndarray, right: np.ndarray, path: Path) -> None:
    from PIL import Image

    frames = [Image.fromarray(np.concatenate([a, b], axis=1)) for a, b in zip(left, right)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=83, loop=0)


def pick_episodes(pool, n: int, min_frames: int) -> list[tuple[int, int]]:
    """Los primeros n episodios (dataset, episodio) de validación, en orden, cuya parte grabada tiene al menos
    `min_frames` cuadros (pasos + 1); sin validación, los de entrenamiento."""
    names = list(pool.logs)
    cands = pool.val if len(pool.val) else pool.index
    ok = [(int(d), int(e)) for d, e in cands if int(pool.logs[names[d]]["steps"][e]) + 1 >= min_frames]
    return ok[:n]


def bench(ckpt: Path | None, registros: Path, engine: Path, out: Path, n: int = 8, horizon: int = 300,
          steps: int = 4, device: str = "cuda") -> dict:
    """Banco completo → resumen.json (PSNR a horizontes 1/10/100/`horizon`) y dos GIF (motor | modelo).

    Solo usa episodios con al menos min(horizon, 100) + L cuadros grabados, para que los horizontes tengan
    datos. Si el modelo tiene estado del mundo, agrega la sección «estado»: acierto medio de las variables a
    los mismos horizontes y acierto por tipo de variable en el horizonte final.
    """
    L, K = 4, 8
    model_fn = None
    if ckpt is not None:
        from popwm.train.train import load_weights

        net, ncfg = load_weights(Path(ckpt))
        L, K = ncfg.ctx, ncfg.hist  # el contexto y las teclas del propio checkpoint
        model_fn = model_step_fn(net, steps, device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(registros)
    names = list(pool.logs)
    episodes = pick_episodes(pool, n, min(horizon, 100) + L)
    with_state = hasattr(model_fn, "reset_state")
    horizons = sorted({h for h in (1, 10, 100) if h <= horizon} | {horizon})
    curves = {"modelo": [], "copia": [], "piso": []}
    state_curves, kind_curves = [], {}
    for k, (d, e) in enumerate(episodes):
        logs = pool.logs[names[d]]
        base = rollout_vs_engine(copy_step_fn(), engine, logs, e, horizon, L=L, K=K)
        curves["copia"].append(base["psnr"])
        curves["piso"].append(base["piso"])
        shown = base
        if model_fn is not None:
            shown = rollout_vs_engine(model_fn, engine, logs, e, horizon, L=L, K=K)
            curves["modelo"].append(shown["psnr"])
            if "estado_acierto" in shown:
                state_curves.append(shown["estado_acierto"])
                for kind, c in shown["estado_por_tipo"].items():
                    kind_curves.setdefault(kind, []).append(c)
        if k < 2:
            _gif(shown["engine"], shown["model"], out / f"rollout_{k}.gif")
    summary = {name: _at(c, horizons) for name, c in curves.items()}
    if with_state:
        final = {kind: _at(c, [horizon])[str(horizon)] for kind, c in kind_curves.items()}
        summary["estado"] = {"acierto": _at(state_curves, horizons), "episodios": len(state_curves),
                             "por_tipo_final": final}
    summary.update({"episodios": len(episodes), "horizonte": horizon, "pasos_muestreo": steps,
                    "checkpoint": str(ckpt) if ckpt else None})
    (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(prog="popwm.eval.rollout", description="Banco de rollout contra el motor")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--registros", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--horizon", type=int, default=300)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    print(json.dumps(bench(a.ckpt, a.registros, a.engine, a.out, a.n, a.horizon, a.steps, a.device), indent=2))


if __name__ == "__main__":
    main()
