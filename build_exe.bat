@echo off
REM Build a single-file executable using pyinstaller
cd %~dp0
pip install -r requirements.txt
pyinstaller --onefile --noconsole app.py

echo Build finished. See dist\app.exe
pause
