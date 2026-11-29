@echo off
taskkill /f /im uvicorn.exe /t >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do (
    taskkill /f /pid %%a >nul 2>&1
)
echo Stopped server on port 8000.
