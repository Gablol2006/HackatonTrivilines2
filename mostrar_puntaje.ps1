$Host.UI.RawUI.WindowTitle = "ChacraEscudo 3K - Puntaje de Validacion Oficial"
Clear-Host
Write-Host ""
Write-Host "  ==========================================================================" -ForegroundColor DarkGreen
Write-Host "    CHACRAESCUDO 3K  |  MODELO ML + DEEP LEARNING (HACKATHON IA PUCP 2026)" -ForegroundColor Green
Write-Host "  ==========================================================================" -ForegroundColor DarkGreen
Write-Host ""

$reportPath = Join-Path $PSScriptRoot "train\ultimo_puntaje.txt"
if (Test-Path $reportPath) {
    Get-Content $reportPath -Encoding UTF8 | ForEach-Object {
        if ($_ -match "ENSAMBLE FINAL") {
            Write-Host $_ -ForegroundColor Yellow
        } elseif ($_ -match "Modelo ML|Modelo DL") {
            Write-Host $_ -ForegroundColor Cyan
        } elseif ($_ -match "SKILL INDIVIDUAL|RH |T  |U |V ") {
            Write-Host $_ -ForegroundColor White
        } else {
            Write-Host $_ -ForegroundColor Gray
        }
    }
} else {
    Write-Host "  No se encontro train\ultimo_puntaje.txt. Ejecuta python train\experimento_alto_puntaje.py" -ForegroundColor Red
}

Write-Host ""
Write-Host "  Para volver a entrenar y evaluar, ejecuta: python train\experimento_alto_puntaje.py" -ForegroundColor DarkCyan
Write-Host ""