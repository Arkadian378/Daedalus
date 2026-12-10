@echo off
rem Tre esperimenti aggiuntivi (baseline senza rete, campionamento congiunto, avversari e full observability)
cd /d "%~dp0"
python -m experiments.extra --plan %*
echo.
echo Premi un tasto per lanciare tutto (Ctrl+C per uscire; si riprende rilanciando lo stesso comando)
pause >nul
python -m experiments.extra %*
pause
