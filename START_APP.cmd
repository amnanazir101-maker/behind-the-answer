@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First start: installing, this takes a few minutes...
  python -m venv .venv
  .venv\Scripts\python -m pip install -q -r requirements.txt
)
echo Opening http://localhost:8541 in your browser. The first page takes about 20 seconds.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8541"
.venv\Scripts\python -m streamlit run app.py --server.port 8541
pause
