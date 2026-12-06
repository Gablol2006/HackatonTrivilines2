import os, sys, torch
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

REPO_TRAIN = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_DATA = os.path.abspath(os.path.join(REPO_TRAIN, "..", "data"))
OUT_DIR = r"C:\Temp\chacra_3080"
os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "oof"), exist_ok=True)

src = open(os.path.join(REPO_TRAIN, "exp.py"), "r", encoding="utf-8").read()
src = src.replace("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {OUT_DIR!r}")
src = src.replace("DATA = os.path.join(HERE, '..', 'data')", f"DATA = {REPO_DATA!r}")
sys.argv = [os.path.join(REPO_TRAIN, "exp.py"), "--queue", os.path.join(REPO_TRAIN, "colas", "_q_3080.txt")]
exec(compile(src, os.path.join(REPO_TRAIN, "exp.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(REPO_TRAIN, "exp.py")})