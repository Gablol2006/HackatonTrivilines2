"""Promedia dos submissions (mismo formato) con pesos dados y recorta RH a [0, 100].

Uso:  .venv\\Scripts\\python train/blend_csv.py A.csv B.csv --wa 0.5 --out salida.csv
"""
import argparse
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument('a'); p.add_argument('b')
p.add_argument('--wa', type=float, nargs='+', default=[0.5], help='peso de A (uno, o uno por variable RH T U V)')
p.add_argument('--out', required=True)
args = p.parse_args()
VARS = ['RH', 'T', 'U', 'V']

A, B = pd.read_csv(args.a), pd.read_csv(args.b)
assert list(A.columns) == list(B.columns) == ['id'] + VARS, 'columnas distintas'
assert len(A) == len(B), 'distinto número de filas'
B = B.set_index('id').loc[A['id']].reset_index()          # mismo orden de ids
assert (A['id'].values == B['id'].values).all()
assert not A[VARS].isna().any().any() and not B[VARS].isna().any().any(), 'hay NaN'

wa = args.wa * 4 if len(args.wa) == 1 else args.wa
out = pd.DataFrame({'id': A['id']})
for v, w in zip(VARS, wa):
    out[v] = (w * A[v] + (1 - w) * B[v]).round(3)
    d = A[v] - B[v]
    print(f'{v}: peso A={w:.2f} | corr(A,B)={np.corrcoef(A[v], B[v])[0, 1]:.4f} | RMS(A-B)={np.sqrt((d ** 2).mean()):.3f}')
out['RH'] = out['RH'].clip(0, 100)
out.to_csv(args.out, index=False)
print('escrito', args.out, out.shape)
