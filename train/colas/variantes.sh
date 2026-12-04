#!/usr/bin/env bash
# Variantes de las familias de Diego (validación b3 y b2, mismas semillas que la base para comparar en pares).
# Resumen en train/logs/variantes.log; detalle en train/logs/variantes_detalle.log
cd "$(dirname "$0")/../.." || exit 1
P=.venv/Scripts/python.exe
LOG=train/logs/variantes.log; DET=train/logs/variantes_detalle.log
paso() { echo "$(date +%H:%M) INICIO $*" >> "$LOG"; "$@" >> "$DET" 2>&1; echo "$(date +%H:%M) FIN($?) $*" >> "$LOG"; grep -E "^== " "$DET" | tail -n 1 >> "$LOG"; }
echo "=== variantes $(date) ===" >> "$LOG"
for v in "--hl 45 --tag _hl45" "--width 96 --tag _w96" "--epochs 45 --tag _e45"; do
  for b in 3 2; do
    for s in 42 101 202; do paso $P train/diego_train.py --fam resnet --seed $s --mode val --block $b $v; done
  done
done
echo "=== fin $(date) ===" >> "$LOG"
