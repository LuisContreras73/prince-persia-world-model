# prince-persia-world-model

World model generativo, condicionado por acciones, del nivel 1 de *Prince of Persia* (SDLPoP). Un
transformer en espacio de píxeles entrenado con flow matching predice el cuadro siguiente a partir del
contexto visual, las acciones del jugador y un estado discreto del nivel. En inferencia reemplaza al
motor: el juego corre en lazo cerrado sobre los cuadros que genera el propio modelo.

![SDLPoP (izquierda) y world model en lazo cerrado (derecha) con la misma secuencia de acciones](media/world_model_vs_motor.gif)

Izquierda: motor SDLPoP. Derecha: modelo en lazo cerrado con la misma secuencia de acciones, 2 pasos de
Euler por cuadro. Video: [`media/world_model_vs_motor.mp4`](media/world_model_vs_motor.mp4).

## Formulación

Se modela la distribución condicional

$$p_\theta\left(x_{t+1},\ s_{t+1} \mid x_{t-L+1:t},\ a_{t-K+1:t},\ s_t\right)$$

donde $x_t \in [0,1]^{3\times200\times320}$ es el cuadro RGB, $a_t$ una de 18 combinaciones de botones y
$s_t$ un vector de variables discretas del nivel. Se usa $L = 4$ cuadros de contexto y $K = 8$ acciones
previas. El simulador corre a 12 pasos por segundo.

## Datos

SDLPoP es determinista dado la semilla y la secuencia de entradas, así que el dataset almacena solo
`(semilla, acciones)` por episodio y los cuadros se re-simulan durante el entrenamiento con un pool de
procesos (`popwm.train.data.LiveLoader`, memoria compartida y prefetch). Esto reduce el almacenamiento en
dos órdenes de magnitud y permite muestrear cualquier ventana sin I/O de video. La reproducibilidad se
verifica por hash de cuadros entre máquinas (`popwm.data.quality`).

Las trayectorias provienen de tres fuentes:

| Fuente | Módulo | Propósito |
|---|---|---|
| Perfiles de jugador (novato, experto, explorador, etc.) | `popwm.agents.profiles`, `behaviors` | Distribución de acciones cercana a la humana |
| Go-Explore sobre celdas del nivel | `popwm.agents.goexplore`, `cells` | Cobertura de salas, combate y estados raros |
| Algoritmo genético sobre secuencias de acciones | `popwm.agents.genetico` | Trayectorias largas que alcanzan la espada y la salida |

Al muestrear ventanas se sobre-representan los cruces de sala (`--cruces`), que son menos del 1 % de los
pasos pero concentran el error del modelo.

## Arquitectura

`popwm.model.net.WorldNet`, un ViT con condicionamiento adaLN-zero (DiT):

- El cuadro ruidoso y los $L$ cuadros de contexto se concatenan por canal y se proyectan en parches de
  8×8, lo que da una grilla de 25×40 = 1000 tokens.
- El vector de condición $c$ suma el embedding del tiempo de flujo $\tau$, la proyección de las $K$
  acciones, el nivel de ruido aplicado al contexto y un embedding por variable del estado $s_t$.
- Una cabeza de estado usa una consulta de atención por variable sobre los tokens finales y predice
  logits para cada variable de $s_{t+1}$.

| Configuración | dim | capas | cabezas |
|---|---|---|---|
| `s` | 384 | 12 | 6 |
| `m` | 512 | 12 | 8 |
| `l` | 768 | 12 | 12 |

El modelo publicado usa la configuración `m`.

## Objetivo

Flow matching con predicción de $x$, siguiendo la parametrización de JiT:

$$x_\tau = \tau\,x + (1-\tau)\,\varepsilon,\qquad \varepsilon \sim \mathcal N(0, I),\qquad \hat v = \frac{\hat x - x_\tau}{1-\tau}$$

$$\mathcal L = \mathbb E\left[\, w \odot \frac{\lVert \hat x_\theta(x_\tau, \tau, c) - x \rVert^2}{\max(1-\tau,\ 0.05)^2} \right] + 0.1\,\sum_v \mathrm{CE}\left(\hat s_{t+1,v},\ s_{t+1,v}\right)$$

- **Pesos por píxel $w$.** En promedio solo cambia el 0,47 % de los píxeles entre cuadros consecutivos.
  Los píxeles que cambian (más un borde de 1 px) pesan $1 + \lambda$ con $\lambda = 16$, la franja del HUD
  pesa ×4 y la caja del personaje ×8.
- **Ruido en el contexto.** Como en GameNGen, durante el entrenamiento el contexto recibe ruido gaussiano
  con nivel muestreado de 10 cubetas, y el modelo recibe la cubeta como condición. Esto le da robustez
  frente a sus propios errores en lazo cerrado.
- **Entrenamiento.** AdamW ($\beta = (0{,}9;\ 0{,}95)$, weight decay 0,01), EMA 0,999, bf16 y
  `torch.compile`.

## Estado del nivel

`popwm.model.state` define $s_t$ a partir del estado interno del motor:

- sala actual;
- espada recogida;
- estado de cada reja, baldosa suelta y poción del nivel;
- pose del personaje (x, y, dirección y cuadro de animación);
- presencia, posición, animación y vida del guardia.

El estado cumple dos funciones. Primero, da memoria de lo que está fuera de pantalla: una reja abierta
desde otra sala o la espada ya recogida. Segundo, restringe la dinámica: en un cambio de sala el modelo
predice la dirección de salida y la sala nueva se obtiene de la tabla de vecinos del nivel
(`room_fix`), que coincidió con el motor en 115 de 115 cruces observados. La sala resultante condiciona
la generación del cuadro.

## Evaluación

`popwm.eval.rollout` ejecuta el modelo en lazo cerrado contra el motor con la misma secuencia de
acciones. Se reporta el PSNR del cuadro generado contra el real a 1, 10 y 100 pasos, y la exactitud del
estado predicho. La línea base es repetir el último cuadro real, que es exigente en este juego porque la
mayor parte de la pantalla es estática.

8 episodios, horizonte de 100 pasos, 2 pasos de Euler:

| Modelo | PSNR t+1 | PSNR t+10 | PSNR t+100 | Sala correcta en t+100 |
|---|---|---|---|---|
| Copiar último cuadro | 28,9 | 26,1 | 19,9 | |
| `m`, estado del personaje | 33,9 | 26,4 | 20,7 | |
| `m`, estado completo + tabla de vecinos | 34,7 | 27,1 | 16,5 | 75 % |

El estado completo mejora el horizonte corto y la consistencia de la sala. A 100 pasos, en cambio, se
degrada la fidelidad de la imagen respecto del estado, así que el modelo publicado es el de la segunda
fila. Entrenar con contexto autogenerado (self-forcing, `--autoregresivo`) no mejoró el horizonte largo
en este régimen de cómputo.

## Limitaciones y trabajo en curso

- Deriva visual en horizontes largos (más de 8 s de juego).
- La persistencia al volver a una sala depende solo del estado discreto. El siguiente paso es condicionar
  con el último cuadro observado de cada sala.
- El entrenamiento y la evaluación se limitan al nivel 1.

## Estructura

```
src/popwm/
  agents/   generación de trayectorias: perfiles, Go-Explore, algoritmo genético
  data/     grabación, exportación, verificación de determinismo y control de calidad
  game/     lectura de niveles (salas, vecinos, objetos)
  model/    WorldNet, flow matching, estado del nivel
  train/    carga de datos por re-simulación y bucle de entrenamiento
  eval/     rollouts en lazo cerrado contra el motor
  play/     cliente interactivo (pygame) que usa solo el modelo
tests/      pruebas unitarias e integración con el motor
```

## Uso

Requiere Python ≥ 3.10, PyTorch con CUDA y `sdlpop-recorder` (motor instrumentado del curso, se instala
aparte).

```bash
pip install -e ".[dev]"
pip install -e ../sdlpop-recorder

# entrenamiento
python -m popwm.train.train --registros registros/ --engine <motor> --out runs/m4 \
    --net m --ctx 4 --hist 8 --estado-principe --peso-principe --canal-principe \
    --compile --max-minutes 180

# evaluación en lazo cerrado
python -m popwm.eval.rollout --ckpt runs/m4/ultimo.pt --registros registros/ --engine <motor> \
    --out eval/m4 --n 8 --horizon 100 --steps 2

# jugar
python -m popwm.play.play --ckpt modelo.pt --start inicio_nivel1.npz --puntos puntos_nivel1.npz --steps 2

pytest
```

Los pesos y los registros no se incluyen por tamaño.

## Referencias

- Valevski et al., *Diffusion Models Are Real-Time Game Engines* (GameNGen), 2024.
- Hafner et al., *Training Agents Inside of Scalable World Models* (Dreamer 4), 2025.
- Li y He, *Back to Basics: Let Denoising Generative Models Denoise* (JiT), 2025.
- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.
- Peebles y Xie, *Scalable Diffusion Models with Transformers* (DiT), ICCV 2023.
- Ecoffet et al., *First return, then explore* (Go-Explore), Nature 2021.
- Huang et al., *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*, 2025.
