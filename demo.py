"""
Demo visual: muestra jugar a un modelo entrenado con el tablero a colores.

Dos formas de verla:
    # 1) Ventana que se va animando sola
    python demo_modelo.py --modelo ppo_raw_curriculum_s0

    # 2) Guardar la partida como GIF (para la presentación o la memoria)
    python demo_modelo.py --modelo ppo_raw_curriculum_s0 --gif demo_ppo.gif

El nombre es el de un archivo de models/results/ (sin .zip).
Opciones útiles: --seed 7 (otra partida), --velocidad 0.1 (segundos entre
movimientos), --salto 3 (enseña 1 de cada 3 movimientos, para partidas largas).
"""

import argparse
import os

import numpy as np

from enviroment import Game2048Env
from evaluate_best_to_csv import cargar_modelo, obs_de_nombre

NOMBRES_ACCION = ["izquierda", "derecha", "arriba", "abajo"]
FLECHAS = ["←", "→", "↑", "↓"]

# Colores del 2048 clásico: ficha -> (fondo, color del número)
COLORES = {
    0: ("#cdc1b4", "#776e65"), 2: ("#eee4da", "#776e65"), 4: ("#ede0c8", "#776e65"),
    8: ("#f2b179", "#f9f6f2"), 16: ("#f59563", "#f9f6f2"), 32: ("#f67c5f", "#f9f6f2"),
    64: ("#f65e3b", "#f9f6f2"), 128: ("#edcf72", "#f9f6f2"), 256: ("#edcc61", "#f9f6f2"),
    512: ("#edc850", "#f9f6f2"), 1024: ("#edc53f", "#f9f6f2"), 2048: ("#edc22e", "#f9f6f2"),
}


def jugar_partida(nombre, carpeta, seed, max_pasos):
    """Juega una partida completa y guarda cada estado para animarlo después.
    Devuelve (lista de frames, mensaje final)."""
    modelo, es_maskable = cargar_modelo(nombre, os.path.join(carpeta, nombre))
    env = Game2048Env(size=4, target_tile=2048,
                      observation_type=obs_de_nombre(nombre),
                      reward_type="raw", invalid_penalty=1.0,
                      max_episode_steps=max_pasos)
    obs, info = env.reset(seed=seed)

    frames = [{"tablero": env.board.copy(), "paso": 0, "score": 0,
               "accion": None, "valido": True}]
    seguidos = 0
    done = trunc = False
    mensaje = ""
    while not (done or trunc):
        if es_maskable:
            accion, _ = modelo.predict(obs, deterministic=True,
                                       action_masks=env.action_masks())
        else:
            accion, _ = modelo.predict(obs, deterministic=True)
        accion = int(accion)
        obs, reward, done, trunc, info = env.step(accion)
        frames.append({"tablero": env.board.copy(), "paso": len(frames),
                       "score": info["score"], "accion": accion,
                       "valido": info["valid_move"]})
        seguidos = 0 if info["valid_move"] else seguidos + 1
        if seguidos >= 100:     # modelo atascado repitiendo un movimiento inválido
            mensaje = "El modelo se atascó repitiendo un movimiento inválido"
            break

    if not mensaje:
        if info["max_tile"] >= env.target_tile:
            mensaje = "¡Llegó a 2048!"
        elif trunc:
            mensaje = "Fin: límite de pasos"
        else:
            mensaje = "Fin: sin movimientos posibles"
    return frames, mensaje


def dibujar(ax, frame, nombre, mensaje_final=None):
    """Dibuja un frame: el tablero con sus colores y una cabecera."""
    import matplotlib.patches as mp
    ax.clear()
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(mp.FancyBboxPatch((-0.05, -0.05), 4.1, 4.1,
                                   boxstyle="round,pad=0.0,rounding_size=0.1",
                                   facecolor="#bbada0", edgecolor="none"))
    tablero = frame["tablero"]
    for i in range(4):
        for j in range(4):
            valor = int(tablero[i, j])
            fondo, texto = COLORES.get(valor, ("#3c3a32", "#f9f6f2"))
            ax.add_patch(mp.FancyBboxPatch(
                (j + 0.06, 3 - i + 0.06), 0.88, 0.88,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=fondo, edgecolor="none"))
            if valor:
                ax.text(j + 0.5, 3 - i + 0.5, str(valor), ha="center", va="center",
                        color=texto, fontweight="bold",
                        fontsize=22 if valor < 100 else 18 if valor < 1000 else 14)

    if frame["accion"] is None:
        accion = "inicio"
    else:
        accion = f"{FLECHAS[frame['accion']]} {NOMBRES_ACCION[frame['accion']]}"
        if not frame["valido"]:
            accion += "  (INVÁLIDO)"
    ax.set_title(f"{nombre}\nMovimiento {frame['paso']}   Puntos: {frame['score']}\n{accion}",
                 fontsize=11, color="#c0392b" if not frame["valido"] else "black")
    if mensaje_final:
        ax.text(2, 2, mensaje_final, ha="center", va="center", fontsize=14,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="round", facecolor="#00000099", edgecolor="none"))


def main():
    ap = argparse.ArgumentParser(description="Demo visual de un modelo jugando al 2048.")
    ap.add_argument("--modelo", required=True,
                    help="Nombre del modelo, p. ej. ppo_raw_curriculum_s0")
    ap.add_argument("--carpeta", default="models/results")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-pasos", type=int, default=2000)
    ap.add_argument("--velocidad", type=float, default=0.15,
                    help="Segundos entre movimientos (ventana).")
    ap.add_argument("--salto", type=int, default=1,
                    help="Enseñar 1 de cada N movimientos (para partidas largas).")
    ap.add_argument("--gif", type=str, default=None,
                    help="Si se indica, guarda la partida en este GIF en vez de abrir ventana.")
    args = ap.parse_args()

    import matplotlib
    if args.gif:
        matplotlib.use("Agg")           # sin ventana: solo se genera el archivo
    import matplotlib.pyplot as plt

    print("Jugando la partida...")
    frames, mensaje = jugar_partida(args.modelo, args.carpeta, args.seed, args.max_pasos)
    visibles = frames[::max(args.salto, 1)]
    if visibles[-1] is not frames[-1]:
        visibles.append(frames[-1])     # que siempre se vea el tablero final
    print(f"Partida de {len(frames) - 1} movimientos. {mensaje}")

    fig, ax = plt.subplots(figsize=(5, 5.6))

    if args.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        # Se repite el último frame unos segundos para que se lea el resultado
        secuencia = visibles + [visibles[-1]] * 12
        fps = max(1, round(1 / args.velocidad))

        def actualizar(k):
            dibujar(ax, secuencia[k], args.modelo,
                    mensaje if k >= len(visibles) - 1 else None)

        anim = FuncAnimation(fig, actualizar, frames=len(secuencia))
        anim.save(args.gif, writer=PillowWriter(fps=fps), dpi=80)
        print(f"GIF guardado en {args.gif}")
    else:
        for k, frame in enumerate(visibles):
            dibujar(ax, frame, args.modelo, mensaje if k == len(visibles) - 1 else None)
            plt.pause(args.velocidad)
            if not plt.fignum_exists(fig.number):    # cerraron la ventana
                return
        print("Cierra la ventana para terminar.")
        plt.show()


if __name__ == "__main__":
    main()