@echo off
call "%~dp0stop.bat"
timeout /t 1 /nobreak >nul
start "" wscript.exe "%~dp0rub_silent.vbs"
echo Restarted server.
