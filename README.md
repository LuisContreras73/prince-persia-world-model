# World model de Prince of Persia (nivel 1)

Proyecto del curso de modelos generativos. La idea es entrenar una red que haga de motor del juego:
recibe los últimos cuadros y las teclas que aprieta el jugador, y dibuja el cuadro siguiente. Al jugar
no corre SDLPoP; cada cuadro lo genera la red a partir de los que ella misma dibujó antes.

![Juego real a la izquierda, world model a la derecha](media/world_model_vs_motor.gif)

A la izquierda está el juego real y a la derecha la red, con las mismas teclas. Desde el primer cuadro
la red solo ve lo que ella generó ([video en mejor calidad](media/world_model_vs_motor.mp4)).

## Cómo funciona

- **Datos.** El motor es determinista, así que no guardamos video: guardamos la semilla y las teclas
  de cada partida y volvemos a simular los cuadros mientras se entrena. Las partidas las juegan agentes
  con distintos estilos (novato, experto, explorador, etc.) y un algoritmo genético que busca llegar
  más lejos en el nivel.
- **Red.** Un transformer sobre parches de 8×8 píxeles del cuadro de 320×200. Se condiciona con los
  cuadros previos, las teclas y un vector con el estado del nivel (sala, espada, rejas, baldosas, pociones,
  guardia). Se entrena con *flow matching*; al jugar bastan 2 pasos de Euler por cuadro.
- **Estado del mundo.** Además del cuadro, la red predice el estado del nivel. Para cambiar de sala
  predice hacia qué lado sale, y la sala nueva se toma de la tabla de vecinos del nivel. Así no puede
  inventar una sala que no corresponde.

## Resultados

Evaluamos con el modelo en lazo cerrado contra el motor real, en 8 partidas de 100 pasos. La métrica
es el PSNR del cuadro generado, en dB. La referencia es "copiar el último cuadro", que es difícil de
superar porque en Prince of Persia la mayor parte de la pantalla no cambia.

| Modelo | 1 paso | 10 pasos | 100 pasos | Sala correcta al paso 100 |
|---|---|---|---|---|
| Copiar el último cuadro | 28,9 | 26,1 | 19,9 | — |
| Modelo de la demo | 33,9 | 26,4 | 20,7 | — |
| Con estado completo y tabla de vecinos | 34,7 | 27,1 | 16,5 | 75 % |

El modelo con estado completo sigue mejor la lógica del nivel (sala, rejas, baldosas), pero a largo
plazo la imagen se le degrada más. Por eso la demo sigue usando el primero. Lo siguiente que vamos a
probar es darle a la red el último cuadro que vio de cada sala, para que al volver a una sala la
dibuje como la dejó.

## Uso

Se necesita el grabador del curso (`sdlpop-recorder`), que se instala aparte.

```bash
pip install -e .
pip install -e ../sdlpop-recorder

# jugar con un modelo entrenado
python -m popwm.play.play --ckpt modelo.pt --start inicio_nivel1.npz --puntos puntos_nivel1.npz --steps 2

# entrenar
python -m popwm.train.train --registros registros/ --engine <ruta al motor> --out runs/prueba \
    --net s --max-minutes 60 --estado --completo --compile

# pruebas
pytest
```

Los pesos y los registros de partidas no están en el repositorio por tamaño.
