#!/usr/bin/env bash
# Lanza SIN SUPERVISIÓN toda la fase "mascara_larga" (5M pasos) y, al final, evalúa y dibuja.
# Uso (desde la carpeta del proyecto):
#     bash lanzar_todo.sh 2>&1 | tee lanzar_todo.log
#
# Orden (lo más importante primero, por si no diera tiempo a todo):
#   1) raw, sin curriculum      2) raw, con curriculum
#   3) combined, sin curriculum 4) combined, con curriculum
# - Lo que ya esté entrenado se salta, así que se puede relanzar sin perder nada.
# - Si un modelo falla, se registra el error y se sigue con el siguiente.
# - Presupuesto de tiempo: pasadas PRESUPUESTO_H horas no se empieza nada nuevo y se
#   corta lo que esté en marcha (solo se pierde el modelo a medias), para que la
#   evaluación final siempre llegue a ejecutarse.
cd "$(dirname "$0")" || exit 1
[ -d .venv ] && source .venv/bin/activate
export PYTHONUNBUFFERED=1   # que Python escriba en directo aunque la salida vaya a "tee"

PRESUPUESTO_H=88
LIMITE=$((PRESUPUESTO_H * 3600))

echo "=== $(date): inicio. Presupuesto de entrenamiento: ${PRESUPUESTO_H} h ==="

# --- Reutilizar modelos ya entrenados en la fase larga (código sin cambios) ---
mkdir -p mascara_larga/models/results mascara_larga/logs
cp -n largo/models/results/{a2c,dqn,qrdqn}_raw_sin_curriculum_s[012].zip mascara_larga/models/results/ 2>/dev/null
cp -n largo/models/results/{a2c,dqn,qrdqn}_combined_sin_curriculum_s[12].zip mascara_larga/models/results/ 2>/dev/null
cp -rn largo/logs/{a2c,dqn,qrdqn}_raw_sin_curriculum_s[012]* mascara_larga/logs/ 2>/dev/null
cp -rn largo/logs/{a2c,dqn,qrdqn}_combined_sin_curriculum_s[12]* mascara_larga/logs/ 2>/dev/null

etapa() {
  local restante=$((LIMITE - SECONDS))
  if [ "$restante" -le 60 ]; then
    echo "=== Sin tiempo: se salta python main.py $* ==="
    return
  fi
  echo "=== $(date) :: python main.py $* (quedan $((restante / 3600)) h de presupuesto) ==="
  timeout "$restante" python main.py "$@"
}

etapa --curriculum no --rewards raw
etapa --curriculum si --rewards raw
etapa --curriculum no --rewards combined
etapa --curriculum si --rewards combined

echo "=== $(date) :: EVALUACIÓN FINAL de todos los modelos ==="
cd mascara_larga || exit 1
python ../evaluate_best_to_csv.py --todos --episodes 200 && python ../plot_comparison.py
echo "=== $(date) :: TERMINADO. Resultados en mascara_larga/results/ ==="