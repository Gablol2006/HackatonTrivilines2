"""Empaqueta las predicciones que usa el blend (cand_G) para pasarlas a otra PC sin reentrenar.

Por cada modelo guarda el PROMEDIO de sus semillas con el mismo formato de nombres que train/preds y train/oof
(semilla ficticia s0), así blend_receta.py funciona igual leyendo el paquete:
    <out>/preds/<modelo>_s0.npy        test (792, 70, 35, 4) float32, modelos entrenados con todo el train
    <out>/oof/<modelo>_s0_b2.npy       bloque 2 (28 may-10 jun), modelos entrenados sin ese bloque
    <out>/oof/<modelo>_s0_b3.npy       bloque 3 (16-29 jun)
Pesa ~600 MB en vez de ~1.8 GB. No va a GitHub: se comparte por Drive o como Dataset privado de Kaggle.

Uso:  .venv\\Scripts\\python train/empaquetar.py --out ..\\paquete_blend_G --zip
"""
import argparse, os, re, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MIEMBROS = ['diego_resnet_e45', 'diego_cross', 'diego_cross_e45', 'diego_gru', 'diego_ridge',
            'hl45_ema_f3', 'hl45_ema', 'dec3dil_ema', 'unet64', 'r_fut__3__2__1_0_1_2_3']
p = argparse.ArgumentParser()
p.add_argument('--out', required=True); p.add_argument('--miembros', nargs='+', default=MIEMBROS)
p.add_argument('--zip', action='store_true', help='además crea <out>.zip')
args = p.parse_args()

def semillas(folder, m, suf):
    rx = re.compile(rf'^{re.escape(m)}_s(\d+){suf}\.npy$')
    return sorted(f for f in os.listdir(os.path.join(HERE, folder)) if rx.match(f))

lineas = []
for folder, sufs in [('preds', ['']), ('oof', ['_b2', '_b3'])]:
    os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    for m in args.miembros:
        for suf in sufs:
            fs = semillas(folder, m, suf)
            assert fs, f'faltan {folder}/{m}_s*{suf}.npy'
            acc = None
            for f in fs:   # promedio acumulado para no tener todas las semillas en RAM
                x = np.load(os.path.join(HERE, folder, f)).astype(np.float32)
                acc = x if acc is None else acc + x
            np.save(os.path.join(args.out, folder, f'{m}_s0{suf}.npy'), acc / len(fs))
            lineas.append(f'{folder}/{m}_s0{suf}.npy  <- promedio de {len(fs)} semillas: ' + ' '.join(re.findall(r'_s(\d+)', ' '.join(fs))))
            print(lineas[-1], flush=True)

with open(os.path.join(args.out, 'LEEME.txt'), 'w', encoding='utf-8') as fh:
    fh.write('Paquete de predicciones del blend cand_G (ver train/ESTADO.md en la rama ft/modelo_ml).\n'
             'Copiar las carpetas preds/ y oof/ dentro de train/ del repo, o pasar --dir <esta carpeta> a blend_receta.py.\n'
             'Formato: float32 (n, 70, 35, 4), unidades reales, variables RH T U V, fila 0 = sur.\n\n' + '\n'.join(lineas) + '\n')
if args.zip:
    z = args.out.rstrip('\\/') + '.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for root, _, files in os.walk(args.out):
            for f in files:
                full = os.path.join(root, f); zf.write(full, os.path.relpath(full, os.path.dirname(args.out.rstrip('\\/'))))
    print('zip:', z, f'{os.path.getsize(z) / 2**20:.0f} MB')
