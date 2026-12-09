#!/usr/bin/env bash
# Cola nocturna (una sola GPU, un modelo a la vez). Cada modelo guarda su resultado al terminar.
# Resumen en train/logs/noche.log; detalle de cada paso en train/logs/noche_detalle.log
cd "$(dirname "$0")/.." || exit 1
P=.venv/Scripts/python.exe
LOG=train/logs/noche.log; DET=train/logs/noche_detalle.log
paso() { echo "$(date +%H:%M) INICIO $*" >> "$LOG"; "$@" >> "$DET" 2>&1; echo "$(date +%H:%M) FIN($?) $*" >> "$LOG"; grep -E "^== " "$DET" | tail -n 1 >> "$LOG"; }

echo "=== cola nocturna $(date) ===" >> "$LOG"

# A) Nuestros miembros reentrenados con TODO el train (test sin las semanas que faltaban)
paso $P train/exp.py --queue train/colas/noche_full.txt
paso $P train/ridge.py --name r_fut__3__2__1_0_1_2_3 --pcs 128 --lam 300 --hl 45 --lagset=-3,-2,-1,0,1,2,3 --folds full

# B) Diego: semillas nuevas en full (resnet y cross)
for s in 303 404 505; do paso $P train/diego_train.py --fam resnet --seed $s --mode full; paso $P train/diego_train.py --fam cross --seed $s --mode full; done

# C) Diego: validación honesta bloque 3 (semillas originales + nuevas)
for s in 42 101 202 303 404 505; do paso $P train/diego_train.py --fam resnet --seed $s --mode val --block 3; paso $P train/diego_train.py --fam cross --seed $s --mode val --block 3; done
for s in 42 101; do paso $P train/diego_train.py --fam gru --seed $s --mode val --block 3; done
paso $P train/diego_train.py --fam ridge --seed 0 --mode val --block 3

# D) Diego: validación honesta bloque 2 (para pesos más robustos)
for s in 42 101 202 303 404 505; do paso $P train/diego_train.py --fam resnet --seed $s --mode val --block 2; paso $P train/diego_train.py --fam cross --seed $s --mode val --block 2; done
for s in 42 101; do paso $P train/diego_train.py --fam gru --seed $s --mode val --block 2; done
paso $P train/diego_train.py --fam ridge --seed 0 --mode val --block 2

# E) Diego: semillas originales en full por separado (para promediar semillas con el mismo peso)
for s in 42 101 202; do paso $P train/diego_train.py --fam resnet --seed $s --mode full; paso $P train/diego_train.py --fam cross --seed $s --mode full; done
for s in 42 101; do paso $P train/diego_train.py --fam gru --seed $s --mode full; done
paso $P train/diego_train.py --fam ridge --seed 0 --mode full

# F) Relleno: más semillas de resnet/cross (full + val en ambos bloques)
for s in 606 707 808; do
  for f in resnet cross; do
    paso $P train/diego_train.py --fam $f --seed $s --mode full
    paso $P train/diego_train.py --fam $f --seed $s --mode val --block 3
    paso $P train/diego_train.py --fam $f --seed $s --mode val --block 2
  done
done
echo "=== fin $(date) ===" >> "$LOG"
