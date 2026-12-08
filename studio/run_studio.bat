@echo off
cd /d "%~dp0\.."
python studio\nn_studio.py
if errorlevel 1 pause
