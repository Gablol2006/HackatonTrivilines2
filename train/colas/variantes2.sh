#!/usr/bin/env bash
# Segunda ronda: 45 épocas (mejor variante de la ronda 1) en cross, 60 épocas en resnet, y resnet e45 entrenado con todo el train.
# Resumen en train/logs/variantes.log; detalle en train/logs/variantes_detalle.log
cd "$(dirname "$0")/../.." || exit 1
P=.venv/Scripts/python.exe
LOG=train/logs/variantes.log; DET=train/logs/variantes_detalle.log
paso() { echo "$(date +%H:%M) INICIO $*" >> "$LOG"; "$@" >> "$DET" 2>&1; echo "$(date +%H:%M) FIN($?) $*" >> "$LOG"; grep -E "^== " "$DET" | tail -n 1 >> "$LOG"; }
echo "=== variantes2 $(date) ===" >> "$LOG"
for b in 3 2; do for s in 42 101 202; do paso $P train/diego_train.py --fam cross --seed $s --mode val --block $b --epochs 45 --tag _e45; done; done
for b in 3 2; do for s in 42 101 202; do paso $P train/diego_train.py --fam resnet --seed $s --mode val --block $b --epochs 60 --tag _e60; done; done
for s in 42 101 202 303 404 505 606 707 808; do paso $P train/diego_train.py --fam resnet --seed $s --mode full --epochs 45 --tag _e45; done
echo "=== fin variantes2 $(date) ===" >> "$LOG"
