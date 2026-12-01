"""
Observa cómo juega un modelo entrenado: una partida paso a paso.

Para cada movimiento enseña el tablero, la acción elegida y lo que "piensa"
el modelo de cada acción:
  - PPO / MaskablePPO / A2C: probabilidad de cada acción (política).
  - DQN / QR-DQN:            valor Q de cada acción.
Al final resume la partida (ficha máxima, puntuación, % de movimientos
inválidos, cuántas veces tuvo la ficha máxima en una esquina...).

Uso (desde la carpeta del proyecto):
    python observar_modelo.py --modelo ppo_raw_curriculum_s0
    python observar_modelo.py --modelo dqn_raw_sin_curriculum_s0 --seed 7 --primeros 5

El nombre es el de la carpeta models/results/ (sin .zip).
"""

import argparse
import os

import numpy as np

from enviroment import Game2048Env
from evaluate_best_to_csv import cargar_modelo, obs_de_nombre

NOMBRES_ACCION = ["izquierda", "derecha", "arriba", "abajo"]


def valores_por_accion(modelo, obs, mascara, es_maskable):
    """Devuelve (tipo, vector de 4 valores) o (None, None) si no se puede leer.
    tipo es 'prob' (política) o 'Q' (valor de la acción)."""
    try:
        import torch
        politica = modelo.policy
        obs_t, _ = politica.obs_to_tensor(obs)
        with torch.no_grad():
            if hasattr(politica, "get_distribution"):          # PPO, A2C, MaskablePPO
                if es_maskable:
                    dist = politica.get_distribution(obs_t, action_masks=mascara)
                else:
                    dist = politica.get_distribution(obs_t)
                return "prob", dist.distribution.probs[0].cpu().numpy()
            if hasattr(politica, "quantile_net"):               # QR-DQN: media de cuantiles
                return "Q", politica.quantile_net(obs_t).mean(dim=1)[0].cpu().numpy()
            return "Q", politica.q_net(obs_t)[0].cpu().numpy()  # DQN
    except Exception:
        return None, None


def texto_tablero(tablero):
    return "\n".join("   " + " ".join(f"{v:5d}" if v else "    ." for v in fila)
                     for fila in tablero)


def ficha_maxima_en_esquina(tablero):
    m = tablero.max()
    esquinas = [tablero[0, 0], tablero[0, -1], tablero[-1, 0], tablero[-1, -1]]
    return bool(m in esquinas)


def main():
    ap = argparse.ArgumentParser(description="Partida paso a paso de un modelo.")
    ap.add_argument("--modelo", required=True,
                    help="Nombre del modelo, p. ej. ppo_raw_curriculum_s0")
    ap.add_argument("--carpeta", default="models/results")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--primeros", type=int, default=8,
                    help="Cuántos movimientos enseñar con todo detalle.")
    ap.add_argument("--cada", type=int, default=50,
                    help="Después, enseñar el tablero cada N movimientos.")
    ap.add_argument("--max-pasos", type=int, default=2000)
    args = ap.parse_args()

    ruta = os.path.join(args.carpeta, args.modelo)
    modelo, es_maskable = cargar_modelo(args.modelo, ruta)

    env = Game2048Env(size=4, target_tile=2048,
                      observation_type=obs_de_nombre(args.modelo),
                      reward_type="raw", invalid_penalty=1.0,
                      max_episode_steps=args.max_pasos)
    obs, info = env.reset(seed=args.seed)

    print(f"Modelo: {args.modelo}  (maskable: {es_maskable}, "
          f"observación: {obs_de_nombre(args.modelo)})")
    print(f"Semilla de la partida: {args.seed}\n")

    contador = np.zeros(4, dtype=int)
    invalidos = 0
    seguidos = 0            # movimientos inválidos seguidos (modelo atascado)
    en_esquina = 0
    paso = 0
    atascado = False
    done = trunc = False

    while not (done or trunc):
        mascara = env.action_masks()
        if es_maskable:
            accion, _ = modelo.predict(obs, deterministic=True, action_masks=mascara)
        else:
            accion, _ = modelo.predict(obs, deterministic=True)
        accion = int(accion)

        detalle = paso < args.primeros
        if detalle:
            tipo, vals = valores_por_accion(modelo, obs, mascara, es_maskable)
            print(f"--- Movimiento {paso + 1} ---")
            print(texto_tablero(env.board))
            if vals is not None:
                etiqueta = "prob." if tipo == "prob" else "Q"
                for a in range(4):
                    marca = "  <- elegida" if a == accion else ""
                    inval = "  (inválida)" if not mascara[a] else ""
                    print(f"   {NOMBRES_ACCION[a]:<10} {etiqueta} = {vals[a]:8.3f}{inval}{marca}")
            else:
                print(f"   acción elegida: {NOMBRES_ACCION[accion]}")
            print()

        obs, reward, done, trunc, info = env.step(accion)
        paso += 1
        contador[accion] += 1
        en_esquina += ficha_maxima_en_esquina(env.board)
        if info["valid_move"]:
            seguidos = 0
        else:
            invalidos += 1
            seguidos += 1
            if seguidos >= 100:      # mismo tablero y misma acción inválida: no saldrá
                atascado = True
                break

        if not detalle and args.cada > 0 and paso % args.cada == 0:
            print(f"--- Movimiento {paso}: ficha máx. {info['max_tile']}, "
                  f"puntuación {info['score']} ---")
            print(texto_tablero(env.board))
            print()

    print("=" * 50)
    print(" RESUMEN DE LA PARTIDA")
    print("=" * 50)
    print(texto_tablero(env.board))
    print(f"\n  Ficha máxima:        {info['max_tile']}")
    print(f"  Puntuación:          {info['score']}")
    print(f"  Movimientos totales: {paso}")
    print(f"  Movimientos inválidos: {invalidos} ({100 * invalidos / max(paso, 1):.1f}%)")
    print(f"  Ficha máxima en una esquina: {100 * en_esquina / max(paso, 1):.1f}% del tiempo")
    print("  Acciones usadas: " + ", ".join(
        f"{NOMBRES_ACCION[a]} {100 * contador[a] / max(paso, 1):.0f}%" for a in range(4)))
    if atascado:
        print("  OJO: el modelo se quedó repitiendo un movimiento inválido "
              "(100 seguidos) y la partida se paró.")
    elif trunc:
        print(f"  La partida se cortó por llegar al límite de {args.max_pasos} pasos.")
    elif info["max_tile"] >= env.target_tile:
        print("  ¡Llegó a la ficha objetivo (2048)!")
    else:
        print("  La partida terminó sin movimientos posibles.")


if __name__ == "__main__":
    main()