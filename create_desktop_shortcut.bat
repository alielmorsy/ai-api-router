@echo off
set SCRIPT_DIR=%~dp0
powershell -NoProfile -ExecutionPolicy Bypass -Command "$wsh = New-Object -ComObject WScript.Shell; $sc = $wsh.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Claude Code Wrapper Tray.lnk'); $sc.TargetPath = 'wscript.exe'; $sc.Arguments = '\"' + '%SCRIPT_DIR%rub_tray.vbs' + '\"'; $sc.WorkingDirectory = '%SCRIPT_DIR%'; $sc.Description = 'Claude Code OpenAI Wrapper Background Tray App'; $sc.Save(); Write-Host 'Shortcut successfully created on your Desktop!'"
pause
