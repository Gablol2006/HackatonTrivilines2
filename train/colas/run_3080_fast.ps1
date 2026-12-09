Set-Location (Join-Path $PSScriptRoot '..\..')
$P = 'python'
$OUT = 'C:\Temp\chacra_3080'
$inicio = Get-Date
if (Test-Path train\runs_v2.csv) { Copy-Item -Force train\runs_v2.csv "$OUT\runs_v2.csv" }

function Paso([string[]]$a) {
    Write-Host "$(Get-Date -Format HH:mm) $($a -join ' ')"
    & $P @a
    if ($LASTEXITCODE -ne 0) { Write-Host "  fallo (codigo $LASTEXITCODE), sigo con el siguiente" }
}

# 1 & 2) GRU base + GRU 45 epocas en un solo proceso optimizado
Paso @('train\colas\_run_diego_batch.py')

# 3) Nuestras CNN con 45 epocas en modo --queue (escribiendo en C:\Temp\chacra_3080)
Paso @('train\colas\_run_exp_queue_temp.py')

# Copiar salidas a train\oof, train\preds y train\runs_v2.csv desde PowerShell y empaquetar
Copy-Item -Force "$OUT\preds\*" train\preds\ -ErrorAction SilentlyContinue
Copy-Item -Force "$OUT\oof\*" train\oof\ -ErrorAction SilentlyContinue
if (Test-Path "$OUT\runs_v2.csv") { Copy-Item -Force "$OUT\runs_v2.csv" train\runs_v2.csv }

$nuevos = @(Get-ChildItem train\oof, train\preds -File | Where-Object { $_.LastWriteTime -ge $inicio } | ForEach-Object { $_.FullName })
Compress-Archive -Path ($nuevos + (Resolve-Path train\runs_v2.csv).Path) -DestinationPath resultados_3080.zip -Force
Write-Host "Listo: resultados_3080.zip con $($nuevos.Count) archivos. Mandarlo de vuelta."