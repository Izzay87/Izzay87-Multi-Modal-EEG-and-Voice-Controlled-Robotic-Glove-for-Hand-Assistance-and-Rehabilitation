@echo off
chcp 65001 >nul
cd /d "%~dp0\.."
if "%~1"=="" (
    if exist "C:\Program Files\Python312\python.exe" (
        "C:\Program Files\Python312\python.exe" terminal_simulations\03_multimodal_terminal_sim.py --mic
    ) else (
        python terminal_simulations\03_multimodal_terminal_sim.py --mic
    )
) else (
    if exist "C:\Program Files\Python312\python.exe" (
        "C:\Program Files\Python312\python.exe" terminal_simulations\03_multimodal_terminal_sim.py %*
    ) else (
        python terminal_simulations\03_multimodal_terminal_sim.py %*
    )
)
if errorlevel 1 pause
