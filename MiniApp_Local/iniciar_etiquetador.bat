@echo off
cd /d "%~dp0\.."
echo Iniciando MiniApp Local de Etiquetado en http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn MiniApp_Local.server:app --host 127.0.0.1 --port 8000
pause
