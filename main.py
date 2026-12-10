"""
Lanza todo el proyecto desde un solo sitio:

    1. ENTRENA  cada algoritmo con cada recompensa, con y sin curriculum.
    2. EVALÚA   los modelos entrenados y guarda los CSV en results/.
    3. DIBUJA   las gráficas comparativas en results/plots/.

Cada entrenamiento usa UN tipo de recompensa ("raw" o "combined") de principio
a fin, con o sin curriculum (target_tile 128 -> 512 -> 2048).

Fases (ver FASES). Cada una entrena, evalúa y dibuja en su propia carpeta, así que
no se pisan. `python main.py` sin argumentos ejecuta solo la fase "mascara_larga":
    mascara_larga : A2C, DQN, QR-DQN y PPO, cada uno SIN y CON máscara de acciones inválidas
              (8 variantes), recompensa raw, con y sin curriculum, 3 semillas,
              5.000.000 de pasos      -> resultados en  mascara_larga/results/  y  mascara_larga/models/results/
    mascara : lo mismo con 1.000.000 de pasos (más rápida)  -> mascara/
    general : (ya ejecutada) los 5 algoritmos, 2 recompensas, con/sin curriculum, 3 semillas,
              1.000.000 de pasos      -> resultados en  results/  y  models/results/
    largo   : (ya ejecutada) 5.000.000 de pasos -> resultados en  largo/results/
Las demás se lanzan con `--fase mascara|general|largo` (o `--fase todo` para todas).

Nombres de las variantes: a2c, dqn, qrdqn, ppoplain = SIN máscara;
a2cmask, dqnmask, qrdqnmask, ppo = CON máscara (ppo es MaskablePPO). Detalles en mascara.py.

Estructura esperada:
    proyecto/
        main.py
        enviroment.py
        evaluate_best_to_csv.py
        plot_comparison.py
        models/                 <- código de los algoritmos
            A2C.py  DQN.py  QR-DQN.py  PPOMaskable.py  PPO_sinMaskable.py
        mascara.py              <- máscara para A2C/DQN/QR-DQN y configuración de PPO del paper
            results/            <- modelos entrenados (se crea sola)
        logs/                   <- TensorBoard (se crea sola)
        results/                <- CSV y gráficas (se crea sola)
        largo/                  <- lo mismo (models/results, logs, results) para la fase larga

Ejemplos:
    python main.py                                             # fase "mascara_larga" completa (48 modelos, 5M)
    python main.py --curriculum no                             # solo sin curriculum (24 modelos)
    python main.py --fase largo                                # solo la fase larga
    python main.py --timesteps 50000 --episodes 20 --seeds 0   # prueba corta de la fase "mascara"
    python main.py --algos ppo dqn --rewards raw --obs log2 one_hot   # compara observaciones
    python main.py --algos ppo ppoplain --rewards raw          # PPO con y sin máscara
"""
import argparse
import importlib.util
import os
import sys
import time
import traceback

# Todas las rutas son relativas a la carpeta de main.py
RAIZ = os.path.dirname(os.path.abspath(__file__))
os.chdir(RAIZ)
sys.path.insert(0, RAIZ)      # para importar enviroment.py, evaluate_best_to_csv.py...

CARPETA_ALGORITMOS = "models"            # aquí está el código de los algoritmos
CARPETA_MODELOS = "models/results"       # aquí se guardan los modelos entrenados
CARPETA_RESULTS = "results"              # CSV y gráficas

# nombre corto -> (archivo, argumentos extra). QR-DQN.py lleva guion, así que se
# carga por ruta. "mascara": True = versión con máscara de acciones inválidas.
ALGORITMOS = {
    "a2c": ("A2C.py", {}),
    "a2cmask": ("A2C.py", {"mascara": True}),
    "dqn": ("DQN.py", {}),
    "dqnmask": ("DQN.py", {"mascara": True}),
    "qrdqn": ("QR-DQN.py", {}),
    "qrdqnmask": ("QR-DQN.py", {"mascara": True}),
    "ppoplain": ("PPO_sinMaskable.py", {}),    # PPO normal (sin máscara)
    "ppo": ("PPOMaskable.py", {}),             # MaskablePPO (con máscara)
}
ALGOS_PPO = ("ppo", "ppoplain")                # aceptan --ppo-config
RECOMPENSAS = ["raw", "combined"]

# Fases que se ejecutan con `python main.py`. Cada una se entrena, se evalúa y se
# dibuja dentro de su propia carpeta ("." = la carpeta del proyecto).
FASES = [
    {"nombre": "mascara_larga", "carpeta": "mascara_larga",
     "algos": ["a2c", "a2cmask", "dqn", "dqnmask", "qrdqn", "qrdqnmask", "ppoplain", "ppo"],
     "rewards": ["raw"],
     "timesteps": 5_000_000, "eval_freq": 250_000},
    {"nombre": "mascara", "carpeta": "mascara",
     "algos": ["a2c", "a2cmask", "dqn", "dqnmask", "qrdqn", "qrdqnmask", "ppoplain", "ppo"],
     "rewards": ["raw"],
     "timesteps": 1_000_000, "eval_freq": 50_000},
    {"nombre": "general", "carpeta": ".",
     "algos": ["a2c", "dqn", "qrdqn", "ppo", "ppoplain"],
     "timesteps": 1_000_000, "eval_freq": 50_000},
    {"nombre": "largo", "carpeta": "largo",
     "algos": ["ppo", "ppoplain", "dqn", "qrdqn"],
     "timesteps": 5_000_000, "eval_freq": 250_000},
]


def cargar_modulo(algoritmo):
    """Importa models/<archivo>.py aunque el nombre no sea un identificador válido."""
    archivo = ALGORITMOS[algoritmo][0]
    ruta = os.path.join(RAIZ, CARPETA_ALGORITMOS, archivo)
    spec = importlib.util.spec_from_file_location(
        "algo_" + os.path.splitext(archivo)[0], ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def construir_plan(algoritmos, recompensas, curriculums, semillas, observaciones):
    """Semilla en el bucle exterior: si falta tiempo, queda completa la matriz
    de las primeras semillas (todos los algoritmos y configuraciones)."""
    plan = []
    for semilla in semillas:
        for obs in observaciones:
            for curriculum in curriculums:
                for recompensa in recompensas:
                    for algoritmo in algoritmos:
                        plan.append((algoritmo, recompensa, curriculum, semilla, obs))
    return plan


# ============================================================
# 1) ENTRENAMIENTO
# ============================================================

def entrenar_todo(plan, timesteps, eval_freq, invalid_penalty, ppo_config="paper",
                  rehacer=False):
    """Entrena cada ejecución del plan. Devuelve la lista de nombres de las
    que han terminado bien."""
    modulos = {}
    resultados = []   # (nombre, estado, segundos)
    terminadas = []

    for i, (algoritmo, recompensa, curriculum, semilla, obs) in enumerate(plan, 1):
        archivo, extra = ALGORITMOS[algoritmo]
        if archivo not in modulos:
            modulos[archivo] = cargar_modulo(algoritmo)
        modulo = modulos[archivo]

        nombre = modulo.nombre_ejecucion(recompensa, curriculum, semilla, obs, **extra)
        if algoritmo in ALGOS_PPO:
            extra = {**extra, "config": ppo_config}

        print("\n" + "#" * 70)
        print(f"# [{i}/{len(plan)}] {nombre}")
        print("#" * 70)

        # Si el modelo final ya existe en esta fase, no se vuelve a entrenar
        if not rehacer and os.path.exists(os.path.join(CARPETA_MODELOS, nombre + ".zip")):
            print("  Ya existe models/results/" + nombre + ".zip -> se salta el entrenamiento.")
            resultados.append((nombre, "existe", 0.0))
            terminadas.append(nombre)
            continue

        inicio = time.time()
        try:
            modulo.entrenar(
                timesteps=timesteps,
                eval_freq=eval_freq,
                seed=semilla,
                curriculum=curriculum,
                reward_type=recompensa,
                invalid_penalty=invalid_penalty,
                obs=obs,
                **extra,
            )
            resultados.append((nombre, "ok", time.time() - inicio))
            terminadas.append(nombre)
        except Exception:
            traceback.print_exc()
            resultados.append((nombre, "ERROR", time.time() - inicio))

    print("\n" + "=" * 70)
    print(" RESUMEN DEL ENTRENAMIENTO")
    print("=" * 70)
    for nombre, estado, segundos in resultados:
        print(f"  {estado:<8} {nombre:<45} {segundos / 60:7.1f} min")

    return terminadas


# ============================================================
# 2) EVALUACIÓN
# ============================================================

def evaluar_todo(nombres, episodios, max_steps):
    """Evalúa los modelos entrenados y guarda los CSV en results/."""
    import evaluate_best_to_csv as ev

    print("\n" + "=" * 70)
    print(f" EVALUACIÓN: {len(nombres)} modelos x {episodios} episodios "
          f"(máx. {max_steps:,} pasos por episodio)")
    print("=" * 70)

    filas = []
    for nombre in nombres:
        ruta = os.path.join(CARPETA_MODELOS, nombre)
        print(f"Evaluando {nombre} ...")
        filas.extend(ev.evaluar_variante(nombre, ruta, episodios,
                                         max_steps=max_steps))

    resumen = ev.resumir(filas)

    ruta_episodios = os.path.join(CARPETA_RESULTS, "eval_resultados.csv")
    ruta_resumen = os.path.join(CARPETA_RESULTS, "eval_resumen.csv")
    ev.guardar_csv(filas, resumen, ruta_episodios, ruta_resumen)
    print(f"\nCSV por episodio: {ruta_episodios}")
    print(f"CSV resumen:      {ruta_resumen}")

    print("\n" + "=" * 90)
    print(f"{'variante':<44} {'recomp.':>10} {'max_tile':>10} {'gano':>8} {'atasc.':>8}")
    print("=" * 90)
    for r in sorted(resumen, key=lambda x: x["recompensa_media"], reverse=True):
        print(f"{r['variante']:<44} "
              f"{r['recompensa_media']:>10.2f} "
              f"{r['max_tile_media']:>10.1f} "
              f"{r['tasa_ganado'] * 100:>7.1f}% "
              f"{r['tasa_atascado'] * 100:>7.1f}%")
    print("=" * 90)

    return ruta_resumen, ruta_episodios


# ============================================================
# 3) GRÁFICAS
# ============================================================

def dibujar_todo(ruta_resumen, ruta_episodios):
    import plot_comparison as pc

    print("\n" + "=" * 70)
    print(" GRÁFICAS")
    print("=" * 70)
    pc.generar_plots(ruta_resumen, ruta_episodios,
                     os.path.join(CARPETA_RESULTS, "plots"))


# ============================================================
# MAIN
# ============================================================

def ejecutar_fase(fase, plan, args, timesteps, eval_freq):
    """Entrena, evalúa y dibuja UNA fase dentro de su carpeta."""
    carpeta = os.path.join(RAIZ, fase["carpeta"])
    os.makedirs(carpeta, exist_ok=True)
    os.chdir(carpeta)       # models/results, logs y results quedan dentro de la carpeta
    try:
        terminadas = entrenar_todo(plan, timesteps, eval_freq, args.invalid_penalty,
                                   args.ppo_config, args.rehacer)
        if not terminadas:
            print("\nNingún entrenamiento terminó bien: no hay nada que evaluar.")
            return
        ruta_resumen, ruta_episodios = evaluar_todo(
            terminadas, args.episodes, args.eval_max_steps
        )
        dibujar_todo(ruta_resumen, ruta_episodios)
    finally:
        os.chdir(RAIZ)


def main():
    parser = argparse.ArgumentParser(
        description="Entrena, evalúa y dibuja: todos los algoritmos con ambas "
                    "recompensas, con y sin curriculum (fases general y larga)."
    )
    parser.add_argument("--fase", choices=["todo", "mascara_larga", "mascara", "general", "largo"],
                        default="mascara_larga",
                        help="Qué fase ejecutar (por defecto 'mascara_larga'; 'todo' = todas).")
    parser.add_argument("--algos", nargs="+", choices=list(ALGORITMOS),
                        default=None,
                        help="Limita los algoritmos (por defecto, los de cada fase).")
    parser.add_argument("--rewards", nargs="+", choices=RECOMPENSAS,
                        default=None,
                        help="Recompensa(s). Por defecto, las de cada fase "
                             "(raw en 'mascara', raw y combined en las demás).")
    parser.add_argument("--obs", nargs="+", choices=["log2", "one_hot"],
                        default=["log2"],
                        help="Tipo(s) de observación. Con 'log2 one_hot' se "
                             "entrena cada configuración con las dos.")
    parser.add_argument("--curriculum", choices=["si", "no", "ambos"],
                        default="ambos")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                        help="Semillas de entrenamiento (cada una repite toda la matriz).")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Timesteps TOTALES de cada ejecución. Si se indica, "
                             "sustituye al de TODAS las fases (útil para pruebas cortas).")
    parser.add_argument("--eval-freq", type=int, default=None,
                        help="Frecuencia de evaluación durante el entrenamiento "
                             "(por defecto, la de cada fase).")
    parser.add_argument("--episodes", type=int, default=200,
                        help="Episodios de la evaluación final de cada modelo.")
    parser.add_argument("--eval-max-steps", type=int, default=10_000,
                        help="Límite de pasos por episodio en la evaluación final "
                             "(en el entrenamiento es 2000).")
    parser.add_argument("--invalid-penalty", type=float, default=1.0,
                        help="Penalización por movimiento inválido en los "
                             "algoritmos SIN máscara (a2c, dqn, qrdqn, ppoplain).")
    parser.add_argument("--rehacer", action="store_true",
                        help="Vuelve a entrenar aunque el modelo ya exista (por defecto "
                             "se salta lo que ya está entrenado en la carpeta de la fase).")
    parser.add_argument("--ppo-config", choices=["paper", "anterior"], default="paper",
                        help="Hiperparámetros de los dos PPO: los del paper de Huang y "
                             "Ontañón (por defecto) o los de las fases anteriores.")
    args = parser.parse_args()

    curriculums = {"si": [True], "no": [False], "ambos": [False, True]}[args.curriculum]

    # Preparar el trabajo de cada fase y enseñarlo antes de empezar
    trabajo = []
    for fase in FASES:
        if args.fase == "todo" or args.fase == fase["nombre"]:
            pass
        else:
            continue
        algos = [a for a in fase["algos"] if args.algos is None or a in args.algos]
        if not algos:
            continue
        timesteps = args.timesteps or fase["timesteps"]
        eval_freq = args.eval_freq or fase["eval_freq"]
        recompensas = args.rewards or fase.get("rewards", RECOMPENSAS)
        plan = construir_plan(algos, recompensas, curriculums, args.seeds, args.obs)
        trabajo.append((fase, plan, timesteps, eval_freq))

    if not trabajo:
        print("No hay nada que ejecutar con esos argumentos.")
        return

    print("=" * 70)
    total = 0
    for fase, plan, timesteps, eval_freq in trabajo:
        pasos = len(plan) * timesteps
        total += pasos
        algos = sorted({p[0] for p in plan}, key=list(ALGORITMOS).index)
        print(f" FASE '{fase['nombre']}': {len(plan)} ejecuciones x {timesteps:,} "
              f"timesteps = {pasos:,}   (carpeta: {fase['carpeta']}/)")
        print(f"     algoritmos: {algos}")
    print(f" TOTAL: {total:,} timesteps")
    print(f"   recompensas: {args.rewards or 'las de cada fase'}   curriculum: {args.curriculum}")
    print(f"   PPO: configuración '{args.ppo_config}'")
    print(f"   semillas:    {args.seeds}   observación: {args.obs}")
    print("=" * 70)

    for fase, plan, timesteps, eval_freq in trabajo:
        print("\n" + "#" * 70)
        print(f"# FASE '{fase['nombre']}'")
        print("#" * 70)
        ejecutar_fase(fase, plan, args, timesteps, eval_freq)


if __name__ == "__main__":
    main()