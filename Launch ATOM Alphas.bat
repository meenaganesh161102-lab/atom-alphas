@echo off
cd /d "%~dp0"
set "PYW=C:\Users\GANESH\AppData\Local\AlphaHarness\venv-b\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=C:\Users\GANESH\AppData\Local\AlphaHarness\venv-a\Scripts\pythonw.exe"
start "" "%PYW%" "%~dp0run_atom_alphas.py"
