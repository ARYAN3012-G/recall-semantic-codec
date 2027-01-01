@echo off
rem Double-click to open the live demo in your browser. Close this window to stop it.
title Recall live demo
cd /d "%~dp0"
echo Starting the Recall live demo. Your browser will open in a few seconds.
echo Keep this window open while you use it.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health -TimeoutSec 1|Out-Null;Start-Process http://localhost:8501;break}catch{Start-Sleep 1}}"
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
pause
