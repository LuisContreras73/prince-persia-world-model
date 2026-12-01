"""Objetivo de entrenamiento y muestreo: flow matching con predicción x (JiT, Dreamer 4).

Convención (papers/01 § 4): x_τ = τ·x + (1−τ)·ε, con τ = 1 el dato limpio. La red predice x̂ y la
velocidad se recupera como v̂ = (x̂ − x_τ)/(1−τ). La pérdida es la «pérdida v» de JiT, es decir el error
de x̂ dividido por (1−τ), con un recorte en 0,05 para que τ → 1 no explote.

Además:
- Ruido en el contexto (GameNGen, diseño § 5.3): al entrenar, cada muestra lleva una cubeta k de 0 a 9
  y su contexto recibe ruido gaussiano de nivel 0,7·k/9. En inferencia se usa una corrupción fija
  pequeña (cubeta 1).
- CAER-lite (diseño § 5.2): solo cambia el 0,47 % de los píxeles por paso; los que cambian (con un
  borde de 1 px) pesan 1 + λ y la franja del HUD (filas 192–199) pesa ×4.
- Peso del príncipe (opcional, `kid_box` en el lote): ×KID_WEIGHT en una caja alrededor del príncipe
  (≈ 1 % del cuadro), para que se aprenda también cuando está quieto y no se disuelva en el rollout.
- Canal del príncipe (opcional, cfg.kid_channel): la caja del objetivo entra como máscara de entrada; al
  muestrear, la del primer paso de Euler sale de la pose actual y las siguientes de la pose predicha
  (argmax de la cabeza de estado): así se dibuja UN príncipe, no un promedio de posiciones (fantasmas).
- Sala a generar (opcional, cfg.room_var): al entrenar, la sala verdadera del objetivo (oculta con prob.
  ROOM_DROP); al muestrear, la actual en el primer paso de Euler y luego la predicha, corregida por la tabla
  de vecinos del nivel (`fix_state`, popwm.model.state.room_fix).
- Contexto propio (`self_force`): en una fracción del lote, el último cuadro del contexto lo genera la propia
  red desde el cuadro anterior. Al jugar, la red solo ve sus cuadros; así aprende a corregir sus errores en
  vez de acumularlos (deriva tras ~100 pasos).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CTX_NOISE_MAX = 0.7
BUCKETS = 10
INFER_BUCKET = 1
TAU_CLIP = 0.05
CAER_LAMBDA = 16.0  # 30-11: 4 → 16; con 4, el príncipe (≈ 1 % del cuadro) se disolvía en el rollout
HUD_ROWS = (192, 200)
HUD_WEIGHT = 4.0
KID_WEIGHT = 8.0  # opcional (--peso-principe): ×8 en la caja del príncipe (popwm.model.kid), aunque esté quieto
STATE_WEIGHT = 0.1  # peso de la entropía cruzada del estado del mundo frente a la pérdida del cuadro
STATE_DROP = 0.1  # al entrenar, a veces se oculta la condición de estado (−1): el modelo tolera no saberlo
KID_MASK_DROP = 0.2  # al entrenar, a veces la máscara del príncipe (canal extra) va en ceros: tolera no tenerla
ROOM_DROP = 0.2  # al entrenar, a veces la sala a generar va como desconocida
SELF_FORCE_STEPS = 2  # pasos de Euler del cuadro propio (los mismos que al jugar)


def _has_state(net) -> bool:
    return bool(getattr(getattr(getattr(net, "_orig_mod", net), "cfg", None), "state_classes", ()))


def _has_kid_channel(net) -> bool:
    return bool(getattr(getattr(getattr(net, "_orig_mod", net), "cfg", None), "kid_channel", False))


def _room_var(net) -> int:
    return int(getattr(getattr(getattr(net, "_orig_mod", net), "cfg", None), "room_var", -1))


def _call(net, x, ctx, actions, tau, bucket, state=None, kid_mask=None, room_next=None):
    """(cuadro, logits del estado o None) para redes con o sin estado del mundo, canal del príncipe y sala a generar."""
    kw = {"kid_mask": kid_mask} if _has_kid_channel(net) else {}
    if _room_var(net) >= 0:
        kw["room_next"] = room_next
    if _has_state(net):
        return net(x, ctx, actions, tau, bucket, state=state, **kw)
    return net(x, ctx, actions, tau, bucket, **kw), None


def _kid_mask_from_state(state: torch.Tensor, names, H: int, W: int) -> torch.Tensor:
    """Máscara [B,1,H,W] de la caja del príncipe según un estado [B,V] (p. ej. el predicho por la cabeza)."""
    from popwm.model.kid import aux_from_state, box_mask, kid_box

    boxes = [kid_box(aux_from_state(row, names)) for row in state.cpu().numpy()]
    return box_mask(torch.tensor(boxes), H, W).to(state.device)


def to_float(u8: torch.Tensor) -> torch.Tensor:
    """uint8 [..., H, W, 3] → float [..., 3, H, W] en [-1, 1]."""
    return (u8.float() / 127.5 - 1).movedim(-1, -3)


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """float [..., 3, H, W] en [-1, 1] → uint8 [..., H, W, 3]."""
    return ((x.float() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).movedim(-3, -1)


def bucket_level(k: torch.Tensor, buckets: int = BUCKETS) -> torch.Tensor:
    return CTX_NOISE_MAX * k.float() / (buckets - 1)


def pixel_weights(prev: torch.Tensor, target: torch.Tensor, kid_box: torch.Tensor | None = None) -> torch.Tensor:
    """Pesos por píxel [B,1,H,W]: 1 + λ en lo que cambió respecto del cuadro anterior (dilatado 3×3), ×4 en el HUD.

    Con `kid_box` [B,4] = (y0, y1, x0, x1) por muestra (extremos finales excluidos, ya recortada al cuadro),
    los pesos dentro de la caja se multiplican por KID_WEIGHT; una caja vacía no cambia nada.
    """
    changed = (prev != target).any(dim=1, keepdim=True).float()
    w = 1 + CAER_LAMBDA * F.max_pool2d(changed, 3, stride=1, padding=1)
    w[..., HUD_ROWS[0]:HUD_ROWS[1], :] *= HUD_WEIGHT
    if kid_box is not None:
        b = kid_box.to(device=w.device, dtype=torch.long)[:, :, None, None]  # [B,4,1,1]
        ys = torch.arange(w.shape[-2], device=w.device)[:, None]
        xs = torch.arange(w.shape[-1], device=w.device)[None, :]
        inside = (ys >= b[:, 0]) & (ys < b[:, 1]) & (xs >= b[:, 2]) & (xs < b[:, 3])  # [B,H,W]; sin .tolist(): no espera a la GPU
        w = w * torch.where(inside, KID_WEIGHT, 1.0)[:, None]
    return w


def _randn(shape, gen, device) -> torch.Tensor:
    return torch.randn(shape, generator=gen).to(device) if gen is not None else torch.randn(shape, device=device)


def flow_loss(net, batch: dict[str, torch.Tensor], gen: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
    """batch: ctx uint8 [B,L,H,W,3], target uint8 [B,H,W,3], actions long [B,K] (ya en el dispositivo).

    Opcional: kid_box [B,4] (caja del príncipe en el objetivo), que multiplica sus pesos por KID_WEIGHT y, si la
    red tiene canal del príncipe (cfg.kid_channel), es su máscara de entrada (ceros con prob. KID_MASK_DROP).
    """
    ctx, x, actions = to_float(batch["ctx"]), to_float(batch["target"]), batch["actions"]
    B, dev = x.shape[0], x.device
    tau = torch.sigmoid(_randn((B,), gen, dev))
    x_tau = tau[:, None, None, None] * x + (1 - tau[:, None, None, None]) * _randn(x.shape, gen, dev)
    k = (torch.randint(0, BUCKETS, (B,), generator=gen) if gen is not None
         else torch.randint(0, BUCKETS, (B,))).to(dev)
    ctx_n = ctx + bucket_level(k)[:, None, None, None, None] * _randn(ctx.shape, gen, dev)
    state = batch.get("state")
    if state is not None and _has_state(net):
        drop = torch.rand(B, device=dev) < STATE_DROP
        state = torch.where(drop[:, None], torch.full_like(state, -1), state)
    kid_mask = None
    if _has_kid_channel(net):
        # Canal del príncipe: caja en el objetivo; a veces se oculta (ceros) para tolerar una máscara ausente.
        kid_mask = torch.zeros_like(x[:, :1])
        if batch.get("kid_box") is not None:
            from popwm.model.kid import box_mask

            keep = (torch.rand(B, device=dev) >= KID_MASK_DROP).float()[:, None, None, None]
            kid_mask = box_mask(batch["kid_box"].to(dev), *x.shape[-2:]) * keep
    room_next, rv = None, _room_var(net)
    if rv >= 0 and batch.get("state_next") is not None:
        room_next = batch["state_next"][:, rv]
        room_next = torch.where(torch.rand(B, device=dev) < ROOM_DROP, torch.full_like(room_next, -1), room_next)
    x_hat, logits = _call(net, x_tau, ctx_n, actions, tau, k, state, kid_mask, room_next)
    x_hat = x_hat.float()
    prev = to_float(batch["prev_true"]) if batch.get("prev_true") is not None else ctx[:, -1]  # qué cambió DE VERDAD
    w = pixel_weights(prev, x, batch.get("kid_box"))
    w = w / w.mean()
    denom = (1 - tau).clamp(min=TAU_CLIP)[:, None, None, None]
    loss = (w * ((x_hat - x) / denom) ** 2).mean()
    stats = {"loss": float(loss.detach()), "mse_cuadro": float(((x_hat.detach() - x) ** 2).mean()),
             "tau_media": float(tau.mean())}
    if logits is not None:
        target = batch.get("state_next")
        ce = torch.zeros((), device=dev)
        if target is not None and bool((target >= 0).any()):
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-1)
            hit = (logits.argmax(-1) == target)[target >= 0].float().mean()
            stats["acierto_estado"] = float(hit)
        loss = loss + STATE_WEIGHT * ce
        stats["ce_estado"] = float(ce.detach())
        stats["loss"] = float(loss.detach())
    return loss, stats


@torch.no_grad()
def sample(net, ctx: torch.Tensor, actions: torch.Tensor, steps: int = 4,
           gen: torch.Generator | None = None, state: torch.Tensor | None = None, return_state: bool = False,
           kid_mask_init: torch.Tensor | None = None, state_names=None, fix_state=None, room_next=None):
    """Genera el cuadro siguiente [B,3,H,W] desde ruido con `steps` pasos de Euler; ctx float [B,L,3,H,W].

    Con estado del mundo: `state` [B,V] es la condición y, si `return_state`, devuelve también el estado
    predicho para el paso siguiente (argmax de la cabeza en la última evaluación).
    Con canal del príncipe (cfg.kid_channel): el primer paso usa `kid_mask_init` [B,1,H,W] (p. ej. la caja de
    la pose actual; None = ceros); con `state_names` (nombres de las V variables), los pasos siguientes usan la
    caja de la pose PREDICHA por la cabeza en la primera evaluación.
    Con sala a generar (cfg.room_var): el primer paso usa `room_next` (None = la sala de `state`) y los
    siguientes la del estado predicho. `fix_state(state, predicho)` corrige el estado predicho (p. ej. la sala
    por la tabla de vecinos, popwm.model.state.room_fix) antes de usarlo y de devolverlo.
    """
    B, dev = ctx.shape[0], ctx.device
    H, W = ctx.shape[-2:]
    x = _randn((B, 3, H, W), gen, dev)
    k = torch.full((B,), INFER_BUCKET, dtype=torch.long, device=dev)
    ctx_n = ctx + bucket_level(k)[:, None, None, None, None] * _randn(ctx.shape, gen, dev)
    taus = torch.linspace(0, 1, steps + 1).tolist()
    kid_mask = None
    if _has_kid_channel(net):
        kid_mask = torch.zeros((B, 1, H, W), device=dev) if kid_mask_init is None else kid_mask_init.to(dev)
    rv = _room_var(net)
    if rv >= 0 and room_next is None and state is not None:
        room_next = state[:, rv]

    def predicted(logits):
        pred = logits.argmax(-1)
        return fix_state(state, pred) if fix_state is not None and state is not None else pred

    for i in range(steps):
        t = taus[i]
        x_hat, logits = _call(net, x, ctx_n, actions, torch.full((B,), t, device=dev), k, state, kid_mask, room_next)
        x_hat = x_hat.float()
        if i == 0 and logits is not None:
            pred = predicted(logits)
            if kid_mask is not None and state_names is not None:
                kid_mask = _kid_mask_from_state(pred, state_names, H, W)
            if rv >= 0:
                room_next = pred[:, rv]
        if i == steps - 1:
            if not return_state:
                return x_hat.clamp(-1, 1)
            return x_hat.clamp(-1, 1), (predicted(logits) if logits is not None else None)
        x = x + (taus[i + 1] - t) * (x_hat - x) / (1 - t)
    raise ValueError("steps debe ser ≥ 1")


@torch.no_grad()
def self_force(net, batch: dict[str, torch.Tensor], frac: float, steps: int = SELF_FORCE_STEPS) -> dict:
    """Reemplaza el último cuadro del contexto de las primeras round(frac·B) muestras por el que genera la red.

    El cuadro t−1 se genera como al jugar: contexto t−L−1..t−2 (`ctx0` + ctx sin su último), teclas t−K−1..t−2
    (`action0` + actions sin la última), estado del cuadro t−2 (`state_prev`), caja del príncipe en t−1
    (`kid_box_prev`) y sala de t−1 (la de `state`). Las condiciones son las VERDADERAS: lo único propio es el
    cuadro. `prev_true` guarda el cuadro real para los pesos de CAER (qué cambió de verdad).
    """
    B = batch["ctx"].shape[0]
    m = int(round(frac * B))
    out = dict(batch)
    out["prev_true"] = batch["ctx"][:, -1]
    if m == 0:
        return out
    ctx = torch.cat([batch["ctx0"][:m, None], batch["ctx"][:m, :-1]], dim=1)
    acts = torch.cat([batch["action0"][:m, None], batch["actions"][:m, :-1]], dim=1)
    kw = {}
    if _has_state(net):
        kw["state"] = batch["state_prev"][:m] if batch.get("state_prev") is not None else None
        rv = _room_var(net)
        if rv >= 0 and batch.get("state") is not None:
            kw["room_next"] = batch["state"][:m, rv]
    if _has_kid_channel(net) and batch.get("kid_box_prev") is not None:
        from popwm.model.kid import box_mask

        kw["kid_mask_init"] = box_mask(batch["kid_box_prev"][:m].to(ctx.device), *ctx.shape[-3:-1])
    x = sample(net, to_float(ctx), acts, steps=steps, **kw)
    new = batch["ctx"].clone()
    new[:m, -1] = to_uint8(x)
    out["ctx"] = new
    return out
