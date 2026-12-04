"""
Evalúa modelos de 2048 y guarda CSV con las métricas.

Puede usarse de dos formas:

1) Como módulo (lo que hace main.py):
       import evaluate_best_to_csv as ev
       filas = ev.evaluar_variante("ppo_raw_s0", "models/ppo_raw_s0", 200)
       resumen = ev.resumir(filas)

2) Como script independiente:
       python evaluate_best_to_csv.py --episodes 200 \
           --variants "ppo_raw_s0=models/ppo_raw_s0,a2c_raw_s0=models/a2c_raw_s0"

En ambos casos, todos los CSVs van a la carpeta results/.
"""

import argparse
import csv
import os
import re
import statistics
import sys
from typing import List, Tuple

import numpy as np

from enviroment import Game2048Env


CARPETA_RESULTS = "results"

# Un modelo sin máscara y determinista, si elige un movimiento inválido, vuelve
# a ver el MISMO tablero (no sale ficha nueva) y repite el mismo movimiento para
# siempre. Tras tantos inválidos seguidos se da la partida por atascada.
MAX_INVALIDOS_SEGUIDOS = 100


# ============================================================
# CARGA DE MODELOS SEGÚN PREFIJO
# ============================================================

def cargar_modelo(nombre: str, ruta: str):
    """
    Carga el modelo adecuado según el prefijo del nombre de la variante.
    Devuelve (modelo, pasar_mascara): si es True, hay que darle la máscara de
    acciones a predict(); si es False, el modelo no la necesita (o la calcula él).
    """
    prefijo = nombre.split("_")[0].lower()

    if prefijo == "ppo":
        from sb3_contrib import MaskablePPO
        return MaskablePPO.load(ruta, device="auto"), True

    if prefijo == "ppoplain":
        from stable_baselines3 import PPO
        return PPO.load(ruta, device="auto"), False

    if prefijo == "a2c":
        from stable_baselines3 import A2C
        return A2C.load(ruta, device="auto"), False

    if prefijo == "dqn":
        from stable_baselines3 import DQN
        return DQN.load(ruta, device="auto"), False

    if prefijo == "qrdqn":
        from sb3_contrib import QRDQN
        return QRDQN.load(ruta, device="auto"), False

    # Versiones con máscara de acciones (ver mascara.py). A2C con máscara es un
    # MaskablePPO (se le pasa la máscara al predecir); DQN y QR-DQN con máscara la
    # calculan ellos mismos a partir del tablero.
    if prefijo == "a2cmask":
        from sb3_contrib import MaskablePPO
        return MaskablePPO.load(ruta, device="auto"), True

    if prefijo == "dqnmask":
        from mascara import DQNMascara
        return DQNMascara.load(ruta, device="auto"), False

    if prefijo == "qrdqnmask":
        from mascara import QRDQNMascara
        return QRDQNMascara.load(ruta, device="auto"), False

    raise ValueError(f"Algoritmo desconocido en variante '{nombre}'")


# ============================================================
# EVALUACIÓN DE UNA VARIANTE
# ============================================================

def obs_de_nombre(nombre: str) -> str:
    """El sufijo _oh del nombre indica que se entrenó con observación one_hot."""
    return "one_hot" if re.search(r"_oh_s\d+$", nombre) else "log2"


def evaluar_variante(
    nombre: str,
    ruta: str,
    episodes: int,
    seed: int = 1234,
    max_steps: int = 10_000,
) -> List[dict]:
    """
    Evalúa un modelo durante `episodes` episodios con acción determinista.
    `max_steps` es el límite de pasos por episodio en evaluación (mucho mayor
    que en entrenamiento, para no truncar a los agentes que juegan bien).
    Devuelve una lista de diccionarios, una fila por episodio.

    Todos evaluamos con target_tile=2048 y reward_type="raw", para que
    la comparación sea justa entre variantes con distinta recompensa de
    entrenamiento. En evaluación los movimientos inválidos NO penalizan
    (invalid_penalty=0), así que "recompensa" es la puntuación de la partida
    y no depende del límite de pasos. Si un modelo se atasca repitiendo un
    movimiento inválido, la partida se corta y se marca como atascada.
    """
    modelo, es_maskable = cargar_modelo(nombre, ruta)

    env = Game2048Env(
        size=4,
        target_tile=2048,
        observation_type=obs_de_nombre(nombre),   # la misma con la que se entrenó
        reward_type="raw",
        invalid_penalty=0.0,
        max_episode_steps=max_steps,
    )

    filas = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = trunc = False
        total_reward = 0.0
        steps = 0
        invalidos = 0   # movimientos que no cambian el tablero
        seguidos = 0    # inválidos consecutivos (para detectar el atasco)
        atascado = 0

        while not (done or trunc):
            if es_maskable:
                am = env.action_masks()
                action, _ = modelo.predict(obs, deterministic=True, action_masks=am)
            else:
                action, _ = modelo.predict(obs, deterministic=True)

            obs, reward, done, trunc, info = env.step(int(action))
            total_reward += float(reward)
            steps += 1
            if info.get("valid_move", True):
                seguidos = 0
            else:
                invalidos += 1
                seguidos += 1
                if seguidos >= MAX_INVALIDOS_SEGUIDOS:
                    atascado = 1
                    break

        max_tile = int(info.get("max_tile", 0))
        filas.append({
            "variante": nombre,
            "episodio": ep,
            "recompensa": total_reward,
            "pasos": steps,
            "invalidos": invalidos,
            "atascado": atascado,
            "max_tile": max_tile,
            # El entorno no devuelve "won" en info: se gana al alcanzar target_tile
            "gano": int(max_tile >= env.target_tile),
            "puntuacion": int(info.get("score", 0)),
        })

    env.close()
    return filas


# ============================================================
# RESUMEN AGREGADO
# ============================================================

def resumir(filas: List[dict]) -> List[dict]:
    por_var: dict[str, list[dict]] = {}
    for f in filas:
        por_var.setdefault(f["variante"], []).append(f)

    resumen = []
    for nombre, grupo in por_var.items():
        recompensas = [g["recompensa"] for g in grupo]
        pasos = [g["pasos"] for g in grupo]
        invalidos = [g["invalidos"] for g in grupo]
        atascado = [g["atascado"] for g in grupo]
        max_tiles = [g["max_tile"] for g in grupo]
        gano = [g["gano"] for g in grupo]
        puntuacion = [g["puntuacion"] for g in grupo]

        resumen.append({
            "variante": nombre,
            "episodios": len(grupo),
            "recompensa_media": statistics.mean(recompensas),
            "recompensa_std": statistics.pstdev(recompensas)
                if len(recompensas) > 1 else 0.0,
            "pasos_media": statistics.mean(pasos),
            # % de movimientos inválidos sobre el total de pasos jugados
            "pct_invalidos": 100.0 * sum(invalidos) / max(sum(pasos), 1),
            # fracción de partidas que se atascaron repitiendo un movimiento inválido
            "tasa_atascado": sum(atascado) / len(atascado),
            "max_tile_media": statistics.mean(max_tiles),
            "max_tile_max": max(max_tiles),
            "tasa_ganado": sum(gano) / len(gano),
            "puntuacion_media": statistics.mean(puntuacion),
        })
    return resumen


# ============================================================
# MODO SCRIPT (evaluación puntual)
# ============================================================

def guardar_csv(filas: List[dict], resumen: List[dict],
                ruta_episodios: str, ruta_resumen: str):
    """Guarda el CSV por episodio y el CSV resumen."""
    os.makedirs(os.path.dirname(ruta_episodios) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(ruta_resumen) or ".", exist_ok=True)

    campos = ["variante", "episodio", "recompensa", "pasos",
              "invalidos", "atascado", "max_tile", "gano", "puntuacion"]
    with open(ruta_episodios, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for fila in filas:
            w.writerow(fila)

    campos_resumen = [
        "variante", "episodios",
        "recompensa_media", "recompensa_std",
        "pasos_media", "pct_invalidos", "tasa_atascado", "max_tile_media", "max_tile_max",
        "tasa_ganado", "puntuacion_media",
    ]
    with open(ruta_resumen, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos_resumen)
        w.writeheader()
        for fila in resumen:
            w.writerow(fila)


def parsear_variantes(cadena: str) -> List[Tuple[str, str]]:
    variantes = []
    for item in cadena.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Variante mal formada: {item}")
        nombre, ruta = item.split("=", 1)
        if ruta.endswith(".zip"):
            ruta = ruta[:-4]
        variantes.append((nombre.strip(), ruta.strip()))
    return variantes


def main():
    ap = argparse.ArgumentParser(
        description="Evalúa modelos de 2048 y guarda CSV en results/."
    )
    ap.add_argument("--episodes", type=int, default=200,
                    help="Episodios de evaluación por variante.")
    ap.add_argument("--variants", type=str, default="",
                    help='Lista "nombre=ruta,nombre=ruta,..."')
    ap.add_argument("--todos", action="store_true",
                    help="Evalúa todos los modelos finales de --carpeta "
                         "(sin entrenar de nuevo).")
    ap.add_argument("--carpeta", type=str, default="models/results",
                    help="Carpeta de los modelos para --todos.")
    ap.add_argument("--out", type=str,
                    default=os.path.join(CARPETA_RESULTS, "eval_resultados.csv"),
                    help="CSV por episodio.")
    ap.add_argument("--out-summary", type=str,
                    default=os.path.join(CARPETA_RESULTS, "eval_resumen.csv"),
                    help="CSV resumen.")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-steps", type=int, default=10_000,
                    help="Límite de pasos por episodio en evaluación.")
    args = ap.parse_args()

    pares = parsear_variantes(args.variants)
    if args.todos:
        # los modelos finales son <nombre>.zip; las carpetas <nombre>_etapaN no cuentan
        for fichero in sorted(os.listdir(args.carpeta)):
            if fichero.endswith(".zip"):
                nombre = fichero[:-4]
                pares.append((nombre, os.path.join(args.carpeta, nombre)))
    if not pares:
        ap.error("indica --variants o --todos")
    print(f"Variantes a evaluar: {len(pares)}")
    for n, r in pares:
        print(f"  - {n}  ->  {r}")

    todas: List[dict] = []
    for nombre, ruta in pares:
        if not os.path.exists(ruta + ".zip") and not os.path.exists(ruta):
            print(f"[AVISO] No existe '{ruta}'. Se omite.", file=sys.stderr)
            continue
        print(f"\nEvaluando {nombre} ...")
        filas = evaluar_variante(nombre, ruta, args.episodes, args.seed,
                                 args.max_steps)
        todas.extend(filas)
        print(f"  episodios: {len(filas)}")

    # CSVs
    resumen = resumir(todas)
    guardar_csv(todas, resumen, args.out, args.out_summary)
    print(f"\nCSV por episodio: {args.out}")
    print(f"CSV resumen:      {args.out_summary}")

    # Tabla consola
    print("\n" + "=" * 90)
    print(f"{'variante':<40} {'recomp.':>10} {'max_tile':>10} {'gano':>8}")
    print("=" * 90)
    for r in sorted(resumen, key=lambda x: x["recompensa_media"], reverse=True):
        print(f"{r['variante']:<40} "
              f"{r['recompensa_media']:>10.2f} "
              f"{r['max_tile_media']:>10.1f} "
              f"{r['tasa_ganado']*100:>7.1f}%")
    print("=" * 90)


if __name__ == "__main__":
    main()