<#
.SYNOPSIS
Start the OpenClaude GUI server and open it in your browser.

.DESCRIPTION
  1. Verifies Ollama is running (starts it if not)
  2. Starts the FastAPI backend (gui/server.py) via uvicorn
  3. Waits for the server to come up
  4. Opens http://localhost:4891 in your default browser

Usage:
  .\start-gui.ps1
  .\start-gui.ps1 -Port 5000               # use a different port
  .\start-gui.ps1 -NoBrowser               # skip auto-open
  .\start-gui.ps1 -GitHubToken ghp_...     # enable GitHub Models (free GPT-4o via Copilot Pro)
  .\start-gui.ps1 -Workspace C:\myproject  # set working dir for agent context
#>

param(
    [int]    $Port        = 4891,
    [switch] $NoBrowser,
    [string] $OllamaModel = "",
    [string] $GitHubToken = $env:GITHUB_TOKEN,
    [string] $Workspace   = (Get-Location).Path
)

$ErrorActionPreference = 'Continue'

function Write-Ok($msg)   { Write-Host "  ✔  $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  ⚠  $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "  ✘  $msg" -ForegroundColor Red }
function Write-Info($msg) { Write-Host "     $msg" -ForegroundColor Gray }
function Write-Header($msg) { Write-Host "`n  $msg" -ForegroundColor Cyan }

# ── Banner ─────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "  ┌─────────────────────────────────────────┐" -ForegroundColor Magenta
Write-Host "  │  OpenClaude GUI  ·  http://localhost:$Port │" -ForegroundColor Magenta
Write-Host "  └─────────────────────────────────────────┘" -ForegroundColor Magenta
Write-Host ""

# ── 1. Python check ────────────────────────────────────────────────────────

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Err "Python not found. Install Python 3.10+ and rerun."
    Write-Info "winget install Python.Python.3.12"
    exit 1
}
Write-Ok "Python: $(python --version 2>&1)"

# ── 2. Check gui/requirements installed ────────────────────────────────────

$uvicornCheck = python -c "import uvicorn" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Warn "uvicorn not found — installing dependencies..."
    python -m pip install --quiet -r "$PSScriptRoot\gui\requirements.txt"
    Write-Ok "Dependencies installed"
} else {
    Write-Ok "Python dependencies OK"
}

# ── 3. Ollama ──────────────────────────────────────────────────────────────

Write-Header "Checking Ollama..."

$ollamaRunning = $false
try {
    $r = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
    $ollamaRunning = $true
    $modelData = $r.Content | ConvertFrom-Json
    $count = $modelData.models.Count
    Write-Ok "Ollama running — $count model(s) installed"
} catch {
    Write-Warn "Ollama not running. Attempting to start..."
    if (Get-Command ollama -ErrorAction SilentlyContinue) {
        Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 4
        try {
            $r2 = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
            Write-Ok "Ollama started successfully"
        } catch {
            Write-Warn "Could not start Ollama. The GUI will still open, but chat will fail."
            Write-Info "Manually run:  ollama serve"
        }
    } else {
        Write-Warn "Ollama not installed. Download from https://ollama.com"
        Write-Info "The GUI will open but models will show as unavailable."
    }
}

# ── 4. Port conflict check ─────────────────────────────────────────────────

$occupied = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($occupied) {
    Write-Warn "Port $Port is already in use. Trying to kill existing process..."
    $pid_ = ($occupied | Select-Object -First 1).OwningProcess
    try {
        Stop-Process -Id $pid_ -Force -ErrorAction Stop
        Start-Sleep -Seconds 1
        Write-Ok "Cleared port $Port"
    } catch {
        Write-Warn "Could not clear port $Port. Change port with: .\start-gui.ps1 -Port 5000"
    }
}

# ── 5. Set environment variables ───────────────────────────────────────────

$env:OPENCLAUDE_GUI_PORT = "$Port"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OPENCLAUDE_WORKSPACE = $Workspace

if ($OllamaModel -ne "") {
    $env:OPENAI_MODEL = $OllamaModel
    Write-Ok "Model hint set to: $OllamaModel"
}

if ($GitHubToken -ne "") {
    $env:GITHUB_TOKEN = $GitHubToken
    Write-Ok "GitHub Models: enabled (token configured → free GPT-4o, Llama 405B, etc.)"
} else {
    Write-Warn "GitHub Models: not configured (add -GitHubToken ghp_... to enable free GPT-4o via Copilot Pro)"
}

Write-Ok "Workspace context: $Workspace"

# ── 6. Launch server ───────────────────────────────────────────────────────

Write-Header "Starting OpenClaude GUI server..."

$serverScript = Join-Path $PSScriptRoot "gui\server.py"
if (-not (Test-Path $serverScript)) {
    Write-Err "gui/server.py not found. Ensure you are in the openclaude directory."
    exit 1
}

# Open browser automatically after a short delay (runs in a background job
# so it doesn't block the server from starting)
if (-not $NoBrowser) {
    $null = Start-Job -ScriptBlock {
        $url = "http://localhost:" + $using:Port
        # Poll until the server is ready (up to 15 s)
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $null = Invoke-WebRequest -Uri "$url/api/status" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
                break
            } catch {}
        }
        Start-Process $url
    }
}

Write-Host ""
Write-Host "  OpenClaude GUI is running. Press Ctrl+C to stop." -ForegroundColor White
Write-Host "  URL: http://localhost:$Port" -ForegroundColor Cyan
Write-Host ""

# Run the server directly in this terminal — output streams here, Ctrl+C stops it cleanly.
Set-Location $PSScriptRoot
try {
    & python $serverScript
} finally {
    # Clean up the browser-opener background job if still pending
    Get-Job | Where-Object { $_.State -eq 'Running' } | Stop-Job
    Get-Job | Remove-Job -Force
    Write-Ok "Shutdown complete."
}
