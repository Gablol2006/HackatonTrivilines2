# Tarea para la PC con RTX 3080 (contexto en train/ESTADO.md). Unas 2.5 h.
#  1) GRU de Diego: 7 semillas mas (hoy solo hay 2), con todo el train y validacion en los bloques 2 y 3.
#  2) GRU con 45 epocas (a resnet y cross les sirvio): validacion con 3 semillas y 9 modelos con todo el train.
#  3) Nuestras CNN con 45 epocas (hoy 25): validacion con las mismas semillas que la version base y modelos con todo el train.
# Uso, desde la raiz del repo (con data/ bajado de Kaggle y el .venv con PyTorch CUDA):
#   powershell -ExecutionPolicy Bypass -File train\colas\tarea_3080.ps1
# Al terminar deja resultados_3080.zip en la raiz del repo: es lo unico que hay que mandar de vuelta.
Set-Location (Join-Path $PSScriptRoot '..\..')
$P = '.venv\Scripts\python.exe'
$inicio = Get-Date
function Paso([string[]]$a) {
    Write-Host "$(Get-Date -Format HH:mm) $($a -join ' ')" -ForegroundColor Cyan
    & $P @a
    if ($LASTEXITCODE -ne 0) { Write-Host "  fallo (codigo $LASTEXITCODE), sigo con el siguiente" -ForegroundColor Red }
}

# 1) GRU base, semillas nuevas
foreach ($s in 202, 303, 404, 505, 606, 707, 808) {
    Paso @('train\diego_train.py', '--fam', 'gru', '--seed', "$s", '--mode', 'full')
    foreach ($b in 2, 3) { Paso @('train\diego_train.py', '--fam', 'gru', '--seed', "$s", '--mode', 'val', '--block', "$b") }
}

# 2) GRU con 45 epocas
foreach ($s in 42, 101, 202) {
    foreach ($b in 2, 3) { Paso @('train\diego_train.py', '--fam', 'gru', '--seed', "$s", '--mode', 'val', '--block', "$b", '--epochs', '45', '--tag', '_e45') }
}
foreach ($s in 42, 101, 202, 303, 404, 505, 606, 707, 808) {
    Paso @('train\diego_train.py', '--fam', 'gru', '--seed', "$s", '--mode', 'full', '--epochs', '45', '--tag', '_e45')
}

# 3) Nuestras CNN con 45 epocas (mismas configuraciones que train/colas/noche_full.txt)
$cnn = @(
    @{ n = 'hl45_ema_f3_e45'; a = @('--w', '96', '--nb', '2', '--hl', '45', '--ema', '0.995', '--lagset=-3,-2,-1,0,1,2,3'); v = @(0, 1, 2); f = @(0, 1, 2, 3) },
    @{ n = 'hl45_ema_e45';    a = @('--w', '96', '--nb', '2', '--hl', '45', '--ema', '0.995');                              v = @(0, 1, 2, 3); f = @(0, 1) },
    @{ n = 'dec3dil_ema_e45'; a = @('--w', '96', '--nb', '2', '--dnb', '3', '--dil', '1', '--hl', '45', '--ema', '0.995'); v = @(0, 1); f = @(0, 1) },
    @{ n = 'unet64_e45';      a = @('--arch', 'unet', '--w', '64', '--hl', '45', '--ema', '0.995');                         v = @(0, 1); f = @(0, 1) }
)
foreach ($c in $cnn) {
    foreach ($s in $c.v) { Paso (@('train\exp.py', '--name', $c.n) + $c.a + @('--epochs', '45', '--folds', '2,3', '--seed', "$s")) }
    foreach ($s in $c.f) { Paso (@('train\exp.py', '--name', $c.n) + $c.a + @('--epochs', '45', '--folds', 'full', '--seed', "$s")) }
}

# Empaquetar solo lo generado por esta tarea (predicciones .npy y el registro de corridas)
$nuevos = @(Get-ChildItem train\oof, train\preds -File | Where-Object { $_.LastWriteTime -ge $inicio } | ForEach-Object { $_.FullName })
Compress-Archive -Path ($nuevos + (Resolve-Path train\runs_v2.csv).Path) -DestinationPath resultados_3080.zip -Force
Write-Host "Listo: resultados_3080.zip con $($nuevos.Count) archivos. Mandarlo de vuelta." -ForegroundColor Green
