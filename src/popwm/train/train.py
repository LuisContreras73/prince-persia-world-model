"""Bucle de entrenamiento reanudable (trabajos de ≤ 12 h en el clúster, encadenables).

- Reanuda desde `out/ultimo.pt` si existe: paso, pesos, EMA y optimizador.
- Guarda cada `ckpt_minutes` y al terminar, de forma atómica, con su `.md5` para verificar al traerlo.
- Los pesos se guardan SIN el prefijo `_orig_mod.` de `torch.compile`: un checkpoint entrenado
  compilado en torch 2.5.1 (clúster) se carga sin compilar en la laptop (torch 2.11).
- `metricas.jsonl`: pérdida, muestras/s y fracción del tiempo esperando datos (el cargador debe dar
  ≥ 2× lo que consume la GPU; si `espera_datos` sube, el cuello de botella es el motor).

Uso (clúster):
  python -m popwm.train.train --registros DIR --engine MOTOR --out DIR --net s --max-minutes 165 --compile
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from popwm.model.flow import flow_loss, self_force
from popwm.model.net import CONFIGS, NetConfig, WorldNet


@dataclass
class TrainConfig:
    net: str = "s"
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.01
    warmup: int = 1000
    batch: int = 64
    ema: float = 0.999
    grad_clip: float = 1.0
    ckpt_minutes: float = 20.0
    max_steps: int | None = None
    max_minutes: float | None = None
    compile: bool = False
    seed: int = 0
    L: int = 4
    K: int = 8
    log_every: int = 50
    state_classes: tuple = ()  # estado del mundo (popwm.model.state); () = sin estado
    residual: bool = False  # salida = último cuadro + cambio
    init_from: str | None = None  # checkpoint de partida (p. ej. de la fase 1) si out/ no tiene ultimo.pt
    kid_channel: bool = False  # canal de entrada con la caja del príncipe (requiere kid_box en el lote)
    room_var: int = -1  # índice de «sala» en el estado: la sala del cuadro a generar es condición (--completo)
    self_force: float = 0.0  # fracción del lote con el último cuadro de contexto generado por la red


def _unwrap(m: torch.nn.Module) -> torch.nn.Module:
    return getattr(m, "_orig_mod", m)


def _strip(sd: dict) -> dict:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def carry_adam(opt, old: dict, net) -> int:
    """Copia los momentos de Adam de un checkpoint de partida a los parámetros de la MISMA forma y posición.

    Sin esto, el ajuste desde otro modelo arranca con Adam vacío: en los primeros pasos cada peso se mueve
    ~lr en la dirección del signo del gradiente, todos a la vez, y el modelo se desarma (humo del 01-12: de
    27 a 16,5 dB en 8 min). El orden de los parámetros es el de registro, y las capas nuevas van al final;
    las de otra forma (estado ampliado) quedan con Adam vacío. Devuelve cuántos parámetros se copiaron."""
    params = list(net.parameters())
    new = opt.state_dict()
    n = 0
    for idx, st in old.get("state", {}).items():
        i = int(idx)
        if i < len(params) and "exp_avg" in st and tuple(st["exp_avg"].shape) == tuple(params[i].shape):
            new["state"][i] = st
            n += 1
    opt.load_state_dict(new)
    return n


def extend_state(src: dict, own: dict) -> dict:
    """Si el estado de `own` tiene MÁS variables al final que el de `src` (p. ej. al pasar al estado completo),
    copia las filas aprendidas (embedding de condición y consultas de la cabeza) y deja las nuevas como en
    `own` (embedding en cero = condición neutra). Las variables nuevas van al final: las viejas son un prefijo."""
    out = dict(src)
    for k in ("state_emb.weight", "state_query"):
        w, o = src.get(k), own.get(k)
        if w is None or o is None or w.shape == o.shape or w.shape[1:] != o.shape[1:] or w.shape[0] > o.shape[0]:
            continue
        new = o.detach().clone().float()
        new[:w.shape[0]] = w.float()
        out[k] = new
    return out


def widen_embed(src: dict, own: dict) -> dict:
    """Si `embed.weight` de `src` solo tiene MENOS canales de entrada que el de `own` (p. ej. al agregar el
    canal del príncipe), lo copia en los primeros canales y deja los nuevos en CERO: la red ampliada devuelve
    lo mismo que la original con cualquier máscara. En otro caso devuelve `src` sin cambios."""
    w, o = src.get("embed.weight"), own.get("embed.weight")
    if w is None or o is None or w.shape == o.shape:
        return src
    if w.dim() != 4 or w.shape[0] != o.shape[0] or w.shape[2:] != o.shape[2:] or w.shape[1] > o.shape[1]:
        return src
    new = torch.zeros(o.shape, dtype=torch.float32, device=w.device)
    new[:, :w.shape[1]] = w.float()
    return {**src, "embed.weight": new}


def save_checkpoint(path: Path, net, ema, opt, step: int, cfg: TrainConfig) -> None:
    path = Path(path)
    data = {"paso": step, "net": _strip(net.state_dict()), "ema": _strip(ema.state_dict()),
            "opt": opt.state_dict(), "cfg": asdict(cfg), "net_cfg": asdict(_unwrap(net).cfg)}
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    path.with_suffix(".pt.md5").write_text(f"{md5}  {path.name}\n", encoding="utf-8")


def load_weights(path: Path, use_ema: bool = True) -> tuple[WorldNet, NetConfig]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = NetConfig(**ck["net_cfg"])
    net = WorldNet(cfg)
    sd = ck["ema" if use_ema else "net"]
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return net.eval(), cfg


def export_weights(ckpt: Path, out: Path) -> Path:
    """Solo los pesos EMA en fp16 (+ configuración): el archivo para jugar, ~1/4 del checkpoint completo."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ema = {k: v.half() if v.is_floating_point() else v for k, v in ck["ema"].items()}
    out = Path(out)
    torch.save({"paso": ck["paso"], "ema": ema, "net_cfg": ck["net_cfg"]}, out)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    out.with_suffix(".pt.md5").write_text(f"{md5}  {out.name}\n", encoding="utf-8")
    return out


def _trim_metrics(path: Path, step: int) -> None:
    """Al reanudar, descarta métricas posteriores al último checkpoint (si el trabajo murió entre medio)."""
    if path.exists():
        keep = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and json.loads(ln)["paso"] <= step]
        path.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")


def train(cfg: TrainConfig, batches: Iterable[dict[str, np.ndarray]], out: Path, device: str) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    cuda = device.startswith("cuda")
    net = WorldNet(replace(CONFIGS[cfg.net], ctx=cfg.L, hist=cfg.K, state_classes=tuple(cfg.state_classes),
                           residual=cfg.residual, kid_channel=cfg.kid_channel, room_var=cfg.room_var)).to(device)
    if cfg.init_from and not (out / "ultimo.pt").exists():
        # Parte de los pesos EMA de otro entrenamiento; los parámetros nuevos (estado) quedan en su inicio:
        # los embeddings del estado empiezan en cero, así que la red arranca igual que la de partida.
        src_ck = torch.load(cfg.init_from, map_location=device, weights_only=False)
        src = src_ck["ema"]
        own = net.state_dict()
        src = widen_embed(src, own)  # canal del príncipe nuevo: pesos en cero, misma salida al empezar
        src = extend_state(src, own)  # estado con variables nuevas al final: se conservan las aprendidas
        # Las capas del estado con otra forma (p. ej. al agregar la pose del príncipe) se reinician; el resto se carga.
        otra_forma = [k for k, v in src.items() if k in own and own[k].shape != v.shape]
        if any(not k.startswith("state_") for k in otra_forma):
            raise ValueError(f"init_from incompatible: capas con otra forma {otra_forma}")
        src = {k: v.float() if v.is_floating_point() else v for k, v in src.items() if k not in otra_forma}
        missing, unexpected = net.load_state_dict(src, strict=False)
        if unexpected or any(not k.startswith(("state_", "room_next")) for k in missing):
            raise ValueError(f"init_from incompatible: faltan {missing}, sobran {unexpected}")
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay,
                            fused=cuda)
    if cfg.init_from and not (out / "ultimo.pt").exists() and "opt" in src_ck:
        print(f"init_from: Adam de {carry_adam(opt, src_ck['opt'], net)} parámetros copiado", flush=True)
    ck_path, metrics = out / "ultimo.pt", out / "metricas.jsonl"
    step = 0
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["paso"])
    _trim_metrics(metrics, step)
    model = torch.compile(net) if cfg.compile else net
    it = iter(batches)
    start = last_ck = tick = time.time()
    wait, samples, motivo = 0.0, 0, None
    with metrics.open("a", encoding="utf-8") as log:
        while True:
            if cfg.max_steps is not None and step >= cfg.max_steps:
                motivo = "max_steps"
                break
            if cfg.max_minutes is not None and (time.time() - start) / 60 >= cfg.max_minutes:
                motivo = "max_minutes"
                break
            t = time.time()
            b = next(it)
            wait += time.time() - t
            batch = {k: torch.as_tensor(np.asarray(b[k])).to(device, non_blocking=True)
                     for k in ("ctx", "target", "actions", "state", "state_next", "kid_box", "ctx0", "action0",
                               "state_prev", "kid_box_prev") if k in b}
            lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
                if cfg.self_force > 0 and "ctx0" in batch:
                    batch = self_force(model, batch, cfg.self_force)
                loss, stats = flow_loss(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - cfg.ema)
            step += 1
            samples += len(batch["target"])
            if step % cfg.log_every == 0:
                now = time.time()
                log.write(json.dumps({"paso": step, **stats, "lr": lr, "muestras_s": samples / (now - tick),
                                      "espera_datos": wait / (now - tick)}) + "\n")
                log.flush()
                tick, wait, samples = now, 0.0, 0
            if (time.time() - last_ck) / 60 >= cfg.ckpt_minutes:
                save_checkpoint(ck_path, net, ema, opt, step, cfg)
                last_ck = time.time()
    save_checkpoint(ck_path, net, ema, opt, step, cfg)
    return {"paso": step, "motivo": motivo}


def main() -> None:
    p = argparse.ArgumentParser(prog="popwm.train.train", description="Entrena el world model (fase 1)")
    p.add_argument("--registros", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--net", default="s", choices=sorted(CONFIGS))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-minutes", type=float, required=True)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ctx", type=int, default=4, help="cuadros de contexto L")
    p.add_argument("--hist", type=int, default=8, help="teclas previas K")
    p.add_argument("--estado", action="store_true", help="estado del mundo del nivel 1 (condición + cabeza)")
    p.add_argument("--estado-principe", action="store_true", help="además, la pose del príncipe en el estado (implica --estado)")
    p.add_argument("--residual", action="store_true", help="salida = último cuadro + cambio")
    p.add_argument("--init-from", help="checkpoint de partida si --out no tiene ultimo.pt")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--peso-principe", action="store_true",
                   help="caja del príncipe en el lote: sus píxeles pesan ×KID_WEIGHT en la pérdida")
    p.add_argument("--canal-principe", action="store_true",
                   help="canal de entrada con la caja del príncipe en el cuadro a generar (requiere "
                        "--estado-principe; pone la caja en el lote, así que implica también --peso-principe)")
    p.add_argument("--completo", action="store_true",
                   help="estado completo: pose del príncipe y del guardia + cruce de sala por la tabla de vecinos, "
                        "y la sala a generar como condición (implica --estado-principe)")
    p.add_argument("--autoregresivo", type=float, default=0.0,
                   help="fracción del lote cuyo último cuadro de contexto lo genera la propia red")
    p.add_argument("--cruces", type=float, default=0.0,
                   help="fracción de ventanas tomadas de los cruces de sala (0 = uniforme)")
    a = p.parse_args()
    if a.completo:
        a.estado_principe = True
    if a.canal_principe and not a.estado_principe:
        p.error("--canal-principe requiere --estado-principe (al jugar, la caja sale de la pose predicha)")
    from popwm.train.data import LiveLoader, load_pool

    cfg = TrainConfig(net=a.net, batch=a.batch, lr=a.lr, max_minutes=a.max_minutes, max_steps=a.max_steps,
                      compile=a.compile, seed=a.seed, L=a.ctx, K=a.hist, residual=a.residual, init_from=a.init_from,
                      warmup=a.warmup, kid_channel=a.canal_principe, self_force=a.autoregresivo)
    spec = None
    if a.estado or a.estado_principe:
        from popwm.model.state import level_state_spec

        spec = level_state_spec(a.engine, 1, kid=a.estado_principe, completo=a.completo)
        cfg.state_classes = tuple(spec.classes)
        if a.completo:
            cfg.room_var = spec.names.index("sala")
    pool = load_pool(a.registros)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with LiveLoader(pool, a.engine, batch=cfg.batch, L=cfg.L, K=cfg.K, workers=a.workers, spec=spec,
                    kid=a.peso_principe or a.canal_principe, cruces=a.cruces, prev=a.autoregresivo > 0,
                    seed=cfg.seed + int(time.time()) % 100000) as loader:  # otra semilla al reanudar: no repetir episodios
        res = train(cfg, loader, a.out, device)
        res["cargador"] = loader.stats
    (a.out / "fin.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
