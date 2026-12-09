#!/usr/bin/env bash
# Tercera ronda: cross con 45 épocas entrenado con todo el train (9 semillas). Se lanza cuando termina variantes2.sh.
cd "$(dirname "$0")/../.." || exit 1
P=.venv/Scripts/python.exe
LOG=train/logs/variantes.log; DET=train/logs/variantes_detalle.log
paso() { echo "$(date +%H:%M) INICIO $*" >> "$LOG"; "$@" >> "$DET" 2>&1; echo "$(date +%H:%M) FIN($?) $*" >> "$LOG"; grep -E "^== " "$DET" | tail -n 1 >> "$LOG"; }
echo "=== variantes3 $(date) ===" >> "$LOG"
for s in 42 101 202 303 404 505 606 707 808; do paso $P train/diego_train.py --fam cross --seed $s --mode full --epochs 45 --tag _e45; done
echo "=== fin variantes3 $(date) ===" >> "$LOG"
