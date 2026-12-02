@echo off
cd /d "%~dp0"
echo ===================================================
echo   ChacraEscudo 3K - Monitor Agroclimatico a 3 km
echo   Abriendo servidor local en http://localhost:3000
echo ===================================================
start "" http://localhost:3000
node app/server.js
pause