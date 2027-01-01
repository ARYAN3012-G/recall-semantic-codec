@echo off
rem Double-click to open the live demo in your browser. Close this window to stop it.
cd /d "%~dp0"
.venv\Scripts\python.exe -m streamlit run app.py
pause
