# Claude Code OpenAI Wrapper - System Tray Manager
# Runs the FastAPI server in the background with a tray icon to Start/Stop/Restart.

[CmdletBinding()]
param(
    [bool]$AutoStart = $true
)

# Ensure single instance
$mutexName = "Global\ClaudeCodeOpenAIWrapper_TrayMutex"
$createdNew = $false
$script:mutex = New-Object System.Threading.Mutex($true, $mutexName, [ref]$createdNew)
if (-not $createdNew) {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show(
        "Claude Code OpenAI Wrapper Tray is already running.`nCheck your system tray / notification area.",
        "Already Running",
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Information
    ) | Out-Null
    exit 0
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

# Working paths
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition }
if (-not $scriptDir) { $scriptDir = (Get-Location).Path }
$logFile = Join-Path $scriptDir "wrapper.log"
$startupShortcut = Join-Path ([Environment]::GetFolderPath('Startup')) "ClaudeCodeWrapperTray.lnk"
$vbsPath = Join-Path $scriptDir "rub_tray.vbs"

# Global state
$script:serverProcess = $null
$script:serverState = "Stopped" # Stopped, Starting, Running

# Vector Icon generators
function New-CircleBase([System.Drawing.Color]$bgColor) {
    $bmp = New-Object System.Drawing.Bitmap 32, 32
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias

    $brush = New-Object System.Drawing.SolidBrush $bgColor
    $g.FillEllipse($brush, 2, 2, 27, 27)
    $brush.Dispose()

    $pen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(80, 0, 0, 0)), 1.5
    $g.DrawEllipse($pen, 2, 2, 27, 27)
    $pen.Dispose()

    return @{ Bitmap = $bmp; Graphics = $g }
}

function Create-RunningIcon {
    $ctx = New-CircleBase ([System.Drawing.Color]::FromArgb(16, 185, 129)) # Emerald Green
    $white = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::White)
    $p1 = New-Object System.Drawing.PointF 11, 9
    $p2 = New-Object System.Drawing.PointF 11, 23
    $p3 = New-Object System.Drawing.PointF 23, 16
    $ctx.Graphics.FillPolygon($white, [System.Drawing.PointF[]]@($p1, $p2, $p3))
    $white.Dispose()
    $ctx.Graphics.Dispose()
    $h = $ctx.Bitmap.GetHicon()
    return [System.Drawing.Icon]::FromHandle($h)
}

function Create-StartingIcon {
    $ctx = New-CircleBase ([System.Drawing.Color]::FromArgb(245, 158, 11)) # Amber
    $white = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::White)
    $ctx.Graphics.FillRectangle($white, 10, 9, 4, 14)
    $ctx.Graphics.FillRectangle($white, 18, 9, 4, 14)
    $white.Dispose()
    $ctx.Graphics.Dispose()
    $h = $ctx.Bitmap.GetHicon()
    return [System.Drawing.Icon]::FromHandle($h)
}

function Create-StoppedIcon {
    $ctx = New-CircleBase ([System.Drawing.Color]::FromArgb(239, 68, 68)) # Red
    $white = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::White)
    $ctx.Graphics.FillRectangle($white, 10, 10, 12, 12)
    $white.Dispose()
    $ctx.Graphics.Dispose()
    $h = $ctx.Bitmap.GetHicon()
    return [System.Drawing.Icon]::FromHandle($h)
}

$iconRunning  = Create-RunningIcon
$iconStarting = Create-StartingIcon
$iconStopped  = Create-StoppedIcon

# Check port listener
function Test-ServerListening {
    try {
        $conn = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
        return ($null -ne $conn)
    } catch {
        return $false
    }
}

# Kill processes on port 8000
function Kill-Port8000Processes {
    try {
        $conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
        foreach ($conn in $conns) {
            if ($conn.OwningProcess -gt 0) {
                taskkill.exe /PID $conn.OwningProcess /T /F 2>$null | Out-Null
            }
        }
    } catch {}
}

# Start Server
function Start-ServerProcess {
    if ($script:serverState -eq "Running") { return }

    # Clean any stale instance on port 8000 first
    Kill-Port8000Processes

    $script:serverState = "Starting"
    Update-UI

    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = "cmd.exe"
        $psi.Arguments = "/c uv run uvicorn main:app --host 0.0.0.0 --port 8000 >> `"$logFile`" 2>&1"
        $psi.WorkingDirectory = $scriptDir
        $psi.CreateNoWindow = $true
        $psi.UseShellExecute = $false
        $psi.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden

        $script:serverProcess = [System.Diagnostics.Process]::Start($psi)
        $notifyIcon.ShowBalloonTip(2000, "Claude Code Wrapper", "Server starting on port 8000...", [System.Windows.Forms.ToolTipIcon]::Info)
    } catch {
        $script:serverState = "Stopped"
        Update-UI
        [System.Windows.Forms.MessageBox]::Show("Failed to launch server: $($_.Exception.Message)", "Launch Error", [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Error) | Out-Null
    }
}

# Stop Server
function Stop-ServerProcess {
    if ($script:serverProcess -and -not $script:serverProcess.HasExited) {
        try {
            taskkill.exe /PID $script:serverProcess.Id /T /F 2>$null | Out-Null
            $script:serverProcess.WaitForExit(2000)
        } catch {}
    }
    $script:serverProcess = $null
    Kill-Port8000Processes

    $script:serverState = "Stopped"
    Update-UI
    $notifyIcon.ShowBalloonTip(2000, "Claude Code Wrapper", "Server has been stopped.", [System.Windows.Forms.ToolTipIcon]::Info)
}

# Restart Server
function Restart-ServerProcess {
    Stop-ServerProcess
    Start-Sleep -Milliseconds 600
    Start-ServerProcess
}

# Tray UI Elements
$notifyIcon = New-Object System.Windows.Forms.NotifyIcon
$contextMenu = New-Object System.Windows.Forms.ContextMenuStrip

# Context Menu Items
$itemTitle = New-Object System.Windows.Forms.ToolStripMenuItem "Claude Code Wrapper"
$itemTitle.Enabled = $false
$itemTitle.Font = New-Object System.Drawing.Font($itemTitle.Font, [System.Drawing.FontStyle]::Bold)

$itemStatus = New-Object System.Windows.Forms.ToolStripMenuItem "Status: Unknown"
$itemStatus.Enabled = $false

$sep1 = New-Object System.Windows.Forms.ToolStripSeparator

$itemStart = New-Object System.Windows.Forms.ToolStripMenuItem "Start"
$itemStart.Add_Click({ Start-ServerProcess })

$itemStop = New-Object System.Windows.Forms.ToolStripMenuItem "Stop"
$itemStop.Add_Click({ Stop-ServerProcess })

$itemRestart = New-Object System.Windows.Forms.ToolStripMenuItem "Restart"
$itemRestart.Add_Click({ Restart-ServerProcess })

$sep2 = New-Object System.Windows.Forms.ToolStripSeparator

$itemDocs = New-Object System.Windows.Forms.ToolStripMenuItem "Open API Docs (Swagger)"
$itemDocs.Add_Click({
    [System.Diagnostics.Process]::Start("http://localhost:8000/docs") | Out-Null
})

$itemRoot = New-Object System.Windows.Forms.ToolStripMenuItem "Open Root URL (localhost:8000)"
$itemRoot.Add_Click({
    [System.Diagnostics.Process]::Start("http://localhost:8000") | Out-Null
})

$itemLog = New-Object System.Windows.Forms.ToolStripMenuItem "View Server Log"
$itemLog.Add_Click({
    if (Test-Path $logFile) {
        [System.Diagnostics.Process]::Start("notepad.exe", "`"$logFile`"") | Out-Null
    } else {
        [System.Windows.Forms.MessageBox]::Show("Log file does not exist yet.", "Info", [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information) | Out-Null
    }
})

$itemFolder = New-Object System.Windows.Forms.ToolStripMenuItem "Open Project Directory"
$itemFolder.Add_Click({
    [System.Diagnostics.Process]::Start("explorer.exe", "`"$scriptDir`"") | Out-Null
})

$sep3 = New-Object System.Windows.Forms.ToolStripSeparator

$itemStartup = New-Object System.Windows.Forms.ToolStripMenuItem "Start with Windows"
$itemStartup.CheckOnClick = $true
$itemStartup.Checked = (Test-Path $startupShortcut)
$itemStartup.Add_Click({
    try {
        if ($itemStartup.Checked) {
            $wshShell = New-Object -ComObject WScript.Shell
            $shortcut = $wshShell.CreateShortcut($startupShortcut)
            $shortcut.TargetPath = "wscript.exe"
            $shortcut.Arguments = "`"$vbsPath`""
            $shortcut.WorkingDirectory = $scriptDir
            $shortcut.Description = "Claude Code OpenAI Wrapper Tray"
            $shortcut.Save()
        } else {
            if (Test-Path $startupShortcut) {
                Remove-Item $startupShortcut -Force
            }
        }
    } catch {
        [System.Windows.Forms.MessageBox]::Show("Failed to toggle startup shortcut: $($_.Exception.Message)", "Error", [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Error) | Out-Null
    }
})

$sep4 = New-Object System.Windows.Forms.ToolStripSeparator

$itemExit = New-Object System.Windows.Forms.ToolStripMenuItem "Exit Tray & Server"
$itemExit.Add_Click({
    $timer.Stop()
    Stop-ServerProcess
    $notifyIcon.Visible = $false
    $notifyIcon.Dispose()
    if ($script:mutex) {
        try { $script:mutex.ReleaseMutex() } catch {}
        $script:mutex.Dispose()
        $script:mutex = $null
    }
    [System.Windows.Forms.Application]::Exit()
})

$contextMenu.Items.AddRange(@(
    $itemTitle,
    $itemStatus,
    $sep1,
    $itemStart,
    $itemStop,
    $itemRestart,
    $sep2,
    $itemDocs,
    $itemRoot,
    $itemLog,
    $itemFolder,
    $sep3,
    $itemStartup,
    $sep4,
    $itemExit
))

$notifyIcon.ContextMenuStrip = $contextMenu

function Update-UI {
    switch ($script:serverState) {
        "Running" {
            $notifyIcon.Icon = $iconRunning
            $notifyIcon.Text = "Claude Code Wrapper: Running (Port 8000)"
            $itemStatus.Text = "Status: Running (Port 8000)"
            $itemStatus.ForeColor = [System.Drawing.Color]::FromArgb(16, 185, 129)
            $itemStart.Enabled = $false
            $itemStop.Enabled = $true
            $itemRestart.Enabled = $true
            $itemDocs.Enabled = $true
            $itemRoot.Enabled = $true
        }
        "Starting" {
            $notifyIcon.Icon = $iconStarting
            $notifyIcon.Text = "Claude Code Wrapper: Starting..."
            $itemStatus.Text = "Status: Starting..."
            $itemStatus.ForeColor = [System.Drawing.Color]::FromArgb(245, 158, 11)
            $itemStart.Enabled = $false
            $itemStop.Enabled = $true
            $itemRestart.Enabled = $false
            $itemDocs.Enabled = $false
            $itemRoot.Enabled = $false
        }
        "Stopped" {
            $notifyIcon.Icon = $iconStopped
            $notifyIcon.Text = "Claude Code Wrapper: Stopped"
            $itemStatus.Text = "Status: Stopped"
            $itemStatus.ForeColor = [System.Drawing.Color]::FromArgb(239, 68, 68)
            $itemStart.Enabled = $true
            $itemStop.Enabled = $false
            $itemRestart.Enabled = $false
            $itemDocs.Enabled = $false
            $itemRoot.Enabled = $false
        }
    }
}

# Double click action: open swagger docs if running, else start
$notifyIcon.Add_DoubleClick({
    if ($script:serverState -eq "Running") {
        [System.Diagnostics.Process]::Start("http://localhost:8000/docs") | Out-Null
    } else {
        Start-ServerProcess
    }
})

# Background status poll timer (runs every 2 seconds on the UI thread)
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 2000
$timer.Add_Tick({
    $isListening = Test-ServerListening

    if ($script:serverState -eq "Starting") {
        if ($isListening) {
            $script:serverState = "Running"
            Update-UI
            $notifyIcon.ShowBalloonTip(2000, "Claude Code Wrapper", "Server is ready on port 8000!", [System.Windows.Forms.ToolTipIcon]::Info)
        } elseif ($script:serverProcess -and $script:serverProcess.HasExited) {
            $script:serverState = "Stopped"
            Update-UI
            $notifyIcon.ShowBalloonTip(3000, "Claude Code Wrapper", "Server process exited on startup. Check wrapper.log.", [System.Windows.Forms.ToolTipIcon]::Error)
        }
    } elseif ($script:serverState -eq "Running") {
        if (-not $isListening) {
            $script:serverState = "Stopped"
            Update-UI
            $notifyIcon.ShowBalloonTip(3000, "Claude Code Wrapper", "Server stopped listening. Check wrapper.log.", [System.Windows.Forms.ToolTipIcon]::Warning)
        }
    } elseif ($script:serverState -eq "Stopped") {
        if ($isListening) {
            $script:serverState = "Running"
            Update-UI
        }
    }
})

# Show NotifyIcon
$notifyIcon.Visible = $true
Update-UI
$timer.Start()

# Auto-start if requested
if ($AutoStart) {
    if (Test-ServerListening) {
        $script:serverState = "Running"
        Update-UI
    } else {
        Start-ServerProcess
    }
}

# Run message loop
try {
    [System.Windows.Forms.Application]::Run()
} finally {
    if ($timer) { $timer.Stop(); $timer.Dispose() }
    if ($notifyIcon) { $notifyIcon.Visible = $false; $notifyIcon.Dispose() }
    if ($script:mutex) {
        try { $script:mutex.ReleaseMutex() } catch {}
        $script:mutex.Dispose()
    }
}
