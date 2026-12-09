#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
while kill -0 2653219 2>/dev/null; do sleep 60; done
git add mascara_larga/results lanzar_todo.log *.py models/*.py lanzar_todo.sh 2>/dev/null
git commit -m "Resultados fase mascara_larga (5M pasos)"
git push
echo "push terminado: $(date)" >> subir_resultados.log