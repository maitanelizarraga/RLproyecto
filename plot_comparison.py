# plot_comparison.py
"""
Genera las gráficas comparativas a partir de los CSV de evaluación y de los
logs de entrenamiento.

Lee por defecto:
    results/eval_resumen.csv      (media/std por variante)
    logs/<variante>_etapaN/evaluations.npz   (curvas de entrenamiento)

Produce (en results/plots/):
    1.  curva_aprendizaje.png        evolución durante el ENTRENAMIENTO
    2.  comparacion_por_algoritmo.png   algoritmos entre sí, con la MISMA reward
    3.  comparacion_por_curriculum.png  raw vs combined, con y sin curriculum

Los nombres de las variantes siguen el patrón:
    {algo}_{reward}_{sin_curriculum|curriculum}[_oh]_s{seed}
donde _oh indica observación one_hot (en los plots el algoritmo aparece
como "ppo-oh", etc., para separarlo de la versión log2).
"""

import argparse
import csv
import glob
import os
import re
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CARPETA_RESULTS = "results"

# Orden en el que se dibujan los algoritmos (los -oh van justo después)
# "...mask" = versión con máscara de acciones; "ppo" es MaskablePPO y "ppoplain" PPO sin máscara
ORDEN_ALGOS = ["a2c", "a2cmask", "dqn", "dqnmask", "qrdqn", "qrdqnmask", "ppoplain", "ppo"]
ORDEN_REWARDS = ["raw", "combined"]
MODOS = ["sin_curriculum", "curriculum"]


# ============================================================
# CARGA DEL CSV Y PARSEO DEL NOMBRE
# ============================================================

def _es_numero(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def cargar_resumen(ruta: str) -> List[dict]:
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta antes la evaluación."
        )
    with open(ruta, newline="", encoding="utf-8") as f:
        return [
            {k: (float(v) if _es_numero(v) else v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


_RE = re.compile(
    r"^(?P<algo>[a-z0-9]+)"
    r"_(?P<reward>raw|combined)"
    r"_(?P<modo>sin_curriculum|curriculum)"
    r"(?P<oh>_oh)?"
    r"_s(?P<seed>\d+)$"
)


def parsear_nombre(nombre: str) -> dict:
    m = _RE.match(nombre)
    if not m:
        return {"algo": "?", "reward": "?", "modo": "?", "seed": 0}
    return {
        "algo": m.group("algo") + ("-oh" if m.group("oh") else ""),
        "reward": m.group("reward"),
        "modo": m.group("modo"),
        "seed": int(m.group("seed")),
    }


def enriquecer(resumen: List[dict]) -> List[dict]:
    for r in resumen:
        r.update(parsear_nombre(r["variante"]))
    return resumen


# ============================================================
# UTILIDADES
# ============================================================

def _algoritmos(resumen) -> List[str]:
    """Algoritmos presentes, en un orden fijo y con sentido."""
    def clave(a):
        base = a.replace("-oh", "")
        pos = ORDEN_ALGOS.index(base) if base in ORDEN_ALGOS else len(ORDEN_ALGOS)
        return (pos, a.endswith("-oh"), a)
    return sorted({r["algo"] for r in resumen}, key=clave)


def _rewards(resumen) -> List[str]:
    presentes = {r["reward"] for r in resumen}
    return [x for x in ORDEN_REWARDS if x in presentes]


def rewards_completos(resumen) -> List[str]:
    """Rewards para los que hay al menos un modelo de CADA algoritmo en CADA modo
    (sin_curriculum / curriculum) presente. Un reward al que le falta algún
    algoritmo o modo es una comparación incompleta y no se dibuja."""
    algos = {r["algo"] for r in resumen}
    modos = {r["modo"] for r in resumen}
    completos = []
    for rw in _rewards(resumen):
        if all(any(r["algo"] == a and r["modo"] == m and r["reward"] == rw
                   for r in resumen) for a in algos for m in modos):
            completos.append(rw)
    return completos


def _media_std(resumen, algo, modo, reward):
    """Media de la recompensa de evaluación de las filas (semillas) de una
    combinación. Barra de error: desviación entre semillas si hay varias; si
    solo hay una, la desviación entre episodios de esa variante."""
    filas = [r for r in resumen
             if r["algo"] == algo and r["modo"] == modo and r["reward"] == reward]
    if not filas:
        return 0.0, 0.0
    medias = [r["recompensa_media"] for r in filas]
    if len(filas) == 1:
        return medias[0], filas[0]["recompensa_std"]
    return float(np.mean(medias)), float(np.std(medias))


def _guardar(fig, carpeta: str, nombre: str):
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"  guardado: {ruta}")


# ============================================================
# 1) CURVA DE APRENDIZAJE (entrenamiento)
# ============================================================

def _curva_etapa_final(nombre, carpeta_logs):
    """Curva de evaluación (pasos, recompensa media) de la ÚLTIMA etapa de una
    ejecución, leída de logs/<nombre>_etapaN/evaluations.npz (lo escribe
    EvalCallback). Solo la última etapa porque es la que se juega con
    target_tile=2048, así que es comparable entre ejecuciones. El eje x son los
    pasos dentro de esa etapa. Devuelve None si no hay logs."""
    rutas = glob.glob(os.path.join(carpeta_logs, f"{nombre}_etapa*", "evaluations.npz"))
    if not rutas:
        return None

    def numero_etapa(ruta):
        return int(re.search(r"_etapa(\d+)$", os.path.basename(os.path.dirname(ruta))).group(1))

    datos = np.load(max(rutas, key=numero_etapa))
    pasos = np.asarray(datos["timesteps"], dtype=float)
    medias = np.asarray(datos["results"], dtype=float).mean(axis=1)
    salto = pasos[1] - pasos[0] if len(pasos) > 1 else pasos[0]
    return pasos - pasos[0] + salto, medias


def plot_curva_aprendizaje(resumen, carpeta, carpeta_logs):
    """Una fila por modo (sin_curriculum / curriculum) y una columna por reward.
    Dentro de cada panel, una línea por algoritmo (media entre semillas y banda
    de ± desviación entre semillas). Rewards distintos NO se mezclan en un panel
    porque la recompensa de entrenamiento no es comparable entre raw y combined.
    Ojo: en los algoritmos sin máscara esta recompensa incluye la penalización
    por movimientos inválidos."""
    algoritmos = _algoritmos(resumen)
    rewards = _rewards(resumen)
    modos = [m for m in MODOS if any(r["modo"] == m for r in resumen)]
    colores = dict(zip(algoritmos, plt.get_cmap("tab10").colors))

    fig, axes = plt.subplots(len(modos), len(rewards), squeeze=False,
                             figsize=(6 * len(rewards), 4 * len(modos)),
                             sharex="col")
    hay_alguna = False
    for i, modo in enumerate(modos):
        for j, reward in enumerate(rewards):
            ax = axes[i][j]
            ax.set_title(f"{modo} | {reward}", fontsize=10)
            ax.grid(alpha=0.3)
            for alg in algoritmos:
                curvas = [_curva_etapa_final(r["variante"], carpeta_logs)
                          for r in resumen
                          if r["algo"] == alg and r["modo"] == modo
                          and r["reward"] == reward]
                curvas = [c for c in curvas if c is not None]
                if not curvas:
                    continue
                n = min(len(c[1]) for c in curvas)   # misma longitud en todas
                x = curvas[0][0][:n]
                y = np.array([c[1][:n] for c in curvas])
                ax.plot(x, y.mean(axis=0), label=alg, color=colores[alg],
                        marker="o", markersize=3)
                if len(curvas) > 1:
                    ax.fill_between(x, y.mean(axis=0) - y.std(axis=0),
                                    y.mean(axis=0) + y.std(axis=0),
                                    color=colores[alg], alpha=0.15)
                hay_alguna = True
            if i == len(modos) - 1:
                ax.set_xlabel("Pasos dentro de la última etapa")
            if j == 0:
                ax.set_ylabel("Recompensa media de evaluación")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)

    if not hay_alguna:
        plt.close(fig)
        print(f"  [skip] no hay evaluations.npz en {carpeta_logs}/")
        return
    fig.suptitle("Curvas de aprendizaje (evaluación durante el entrenamiento)")
    _guardar(fig, carpeta, "curva_aprendizaje.png")


# ============================================================
# 2) COMPARACIÓN ENTRE ALGORITMOS (misma reward)
# ============================================================

def plot_comparacion_por_algoritmo(resumen, carpeta):
    """Un panel por reward (raw | combined): así cada algoritmo se compara solo
    con otros entrenados con la MISMA recompensa. Dentro de cada panel, una
    barra por algoritmo y modo (sin curriculum / con curriculum)."""
    algoritmos = _algoritmos(resumen)
    rewards = _rewards(resumen)
    modos = [m for m in MODOS if any(r["modo"] == m for r in resumen)]
    colores = {"sin_curriculum": "#1f77b4", "curriculum": "#2ca02c"}

    fig, axes = plt.subplots(1, len(rewards), squeeze=False, sharey=True,
                             figsize=(max(7, 1.6 * len(algoritmos) + 3) * len(rewards), 5))
    x = np.arange(len(algoritmos))
    ancho = 0.8 / max(len(modos), 1)

    for ax, reward in zip(axes[0], rewards):
        for k, modo in enumerate(modos):
            valores, errores = [], []
            for alg in algoritmos:
                media, error = _media_std(resumen, alg, modo, reward)
                valores.append(media)
                errores.append(error)
            ax.bar(x + k * ancho - 0.4 + ancho / 2, valores, ancho,
                   yerr=errores, capsize=3, label=modo, color=colores[modo])
        ax.set_xticks(x)
        ax.set_xticklabels(algoritmos)
        ax.set_title(f"Entrenados con reward = {reward}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    axes[0][0].set_ylabel("Recompensa media de evaluación")
    fig.suptitle("Comparación entre algoritmos (misma reward de entrenamiento)")
    _guardar(fig, carpeta, "comparacion_por_algoritmo.png")


# ============================================================
# 3) RAW vs COMBINED, CON Y SIN CURRICULUM
# ============================================================

def plot_comparacion_por_curriculum(resumen, carpeta):
    """Para cada situación (sin_curriculum vs curriculum), compara
    raw vs combined por algoritmo. Dos subplots, uno por situación."""
    algoritmos = _algoritmos(resumen)
    rewards = _rewards(resumen)
    modos = [m for m in MODOS if any(r["modo"] == m for r in resumen)]

    if not algoritmos or len(rewards) < 2:
        print("  [skip] comparacion_por_curriculum.png: hace falta más de un reward completo")
        return

    fig, axes = plt.subplots(1, len(modos), squeeze=False, sharey=True,
                             figsize=(7 * len(modos), 5))
    colores = {"raw": "#1f77b4", "combined": "#ff7f0e"}

    for ax, modo in zip(axes[0], modos):
        x = np.arange(len(algoritmos))
        ancho = 0.8 / max(len(rewards), 1)
        for k, reward in enumerate(rewards):
            valores, errores = [], []
            for alg in algoritmos:
                media, error = _media_std(resumen, alg, modo, reward)
                valores.append(media)
                errores.append(error)
            ax.bar(x + k * ancho - 0.4 + ancho / 2, valores, ancho,
                   yerr=errores, capsize=3, label=reward,
                   color=colores.get(reward))
        ax.set_xticks(x)
        ax.set_xticklabels(algoritmos)
        ax.set_title(f"Modo: {modo}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="reward")

    axes[0][0].set_ylabel("Recompensa media de evaluación")
    fig.suptitle("Raw vs combined dentro de cada situación (con/sin curriculum)")
    _guardar(fig, carpeta, "comparacion_por_curriculum.png")


# ============================================================
# MAIN
# ============================================================

def generar_plots(ruta_resumen: str, ruta_episodios: str, outdir: str,
                  carpeta_logs: str = "logs", incluir_incompletos: bool = False):
    """Carga el resumen y genera las 3 gráficas en `outdir`.
    `ruta_episodios` ya no se usa; se mantiene para no cambiar main.py."""
    print("Cargando CSV...")
    resumen = enriquecer(cargar_resumen(ruta_resumen))
    print(f"  variantes en resumen: {len(resumen)}")

    if not incluir_incompletos:
        completos = rewards_completos(resumen)
        omitidos = [x for x in _rewards(resumen) if x not in completos]
        if omitidos:
            print(f"  rewards incompletos, no se dibujan: {omitidos} "
                  f"(usa --incluir-incompletos para verlos)")
        resumen = [r for r in resumen if r["reward"] in completos]
        if not resumen:
            print("  [aviso] ningún reward tiene todos los algoritmos y modos; "
                  "no hay nada que dibujar.")
            return

    os.makedirs(outdir, exist_ok=True)

    print("\nGenerando plots...")
    plot_curva_aprendizaje(resumen, outdir, carpeta_logs)
    plot_comparacion_por_algoritmo(resumen, outdir)
    plot_comparacion_por_curriculum(resumen, outdir)

    print(f"\nListo. Figuras en {outdir}/")


def main():
    ap = argparse.ArgumentParser(
        description="Genera las gráficas comparativas a partir de los CSV de evaluación."
    )
    ap.add_argument("--summary", type=str,
                    default=os.path.join(CARPETA_RESULTS, "eval_resumen.csv"))
    ap.add_argument("--logs", type=str, default="logs",
                    help="Carpeta con los logs de entrenamiento (TensorBoard).")
    ap.add_argument("--outdir", type=str,
                    default=os.path.join(CARPETA_RESULTS, "plots"))
    ap.add_argument("--incluir-incompletos", action="store_true",
                    help="Dibuja también los rewards a los que les faltan algoritmos o modos.")
    args = ap.parse_args()

    generar_plots(args.summary, "", args.outdir, args.logs, args.incluir_incompletos)


if __name__ == "__main__":
    main()