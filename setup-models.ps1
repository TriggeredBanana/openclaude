<#
.SYNOPSIS
One-time setup: installs all required tools and Ollama models optimised
for the RTX 5070 Ti (16 GB VRAM) + Ryzen 7 5800X3D + 64 GB DDR4 system.

.DESCRIPTION
Run this script ONCE before using OpenClaude GUI for the first time.
It will:
  1. Check prerequisites (Python, Node.js, Bun, Ollama, ripgrep)
  2. Install Python dependencies for the GUI server
  3. Pull the four recommended Ollama models
  4. Optionally build the OpenClaude CLI (for agent mode)

Usage:
  .\setup-models.ps1
  .\setup-models.ps1 -SkipBuild        # skip bun run build
  .\setup-models.ps1 -FastOnly         # pull only the two 14B models
  .\setup-models.ps1 -SkipModels       # skip model downloads
#>

param(
    [switch]$SkipBuild,
    [switch]$FastOnly,
    [switch]$SkipModels
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ── Helpers ────────────────────────────────────────────────────────────────

function Write-Header($msg) {
    Write-Host "`n━━━  $msg  ━━━" -ForegroundColor Cyan
}

function Write-Ok($msg)   { Write-Host "  ✔  $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  ⚠  $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "  ✘  $msg" -ForegroundColor Red }
function Write-Info($msg) { Write-Host "     $msg" -ForegroundColor Gray }

function Test-Cmd($name) {
    $null -ne (Get-Command $name -ErrorAction SilentlyContinue)
}

function Assert-Cmd($name, $installHint) {
    if (-not (Test-Cmd $name)) {
        Write-Err "$name not found."
        Write-Info "Install it: $installHint"
        exit 1
    }
    Write-Ok "$name found"
}

# ── Banner ─────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "  ╔════════════════════════════════════════════════════╗" -ForegroundColor Magenta
Write-Host "  ║      OpenClaude GUI — First-Time Setup             ║" -ForegroundColor Magenta
Write-Host "  ║  RTX 5070 Ti 16 GB · Ryzen 7 5800X3D · 64 GB DDR4 ║" -ForegroundColor Magenta
Write-Host "  ╚════════════════════════════════════════════════════╝" -ForegroundColor Magenta
Write-Host ""

# ── 1. Prerequisites ───────────────────────────────────────────────────────

Write-Header "1 / 5  Prerequisites"

Assert-Cmd "python"  "winget install Python.Python.3.12"
Assert-Cmd "node"    "winget install OpenJS.NodeJS.LTS"
Assert-Cmd "ollama"  "winget install Ollama.Ollama   OR   https://ollama.com"

$pyVersion = python --version 2>&1
Write-Ok "Python: $pyVersion"

$nodeVersion = node --version 2>&1
$nodeMajor = [int]($nodeVersion -replace 'v(\d+).*','$1')
if ($nodeMajor -lt 20) {
    Write-Err "Node.js v$nodeMajor detected. Require >= 20."
    Write-Info "winget install OpenJS.NodeJS.LTS"
    exit 1
}
Write-Ok "Node.js: $nodeVersion"

if (Test-Cmd "bun") {
    Write-Ok "Bun: $(bun --version)"
} else {
    Write-Warn "Bun not found (only needed for agent mode / rebuilding from source)."
    Write-Info  "Install: winget install Oven-sh.Bun   OR   irm bun.sh/install.ps1 | iex"
}

if (Test-Cmd "rg") {
    Write-Ok "ripgrep: found"
} else {
    Write-Warn "ripgrep not found (needed for GrepTool in agent mode)."
    Write-Info  "Install: winget install BurntSushi.ripgrep.MSVC"
}

# ── 2. Python deps ─────────────────────────────────────────────────────────

Write-Header "2 / 5  Installing Python dependencies"

$guiDir = Join-Path $PSScriptRoot "gui"
$reqFile = Join-Path $guiDir "requirements.txt"

if (-not (Test-Path $reqFile)) {
    Write-Err "gui/requirements.txt not found. Are you in the openclaude directory?"
    exit 1
}

Write-Info "pip install -r gui/requirements.txt ..."
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r $reqFile
Write-Ok "Python dependencies installed"

# ── 3. Ollama models ───────────────────────────────────────────────────────

if (-not $SkipModels) {
    Write-Header "3 / 5  Pulling Ollama models"
    Write-Info "This will download 8–40 GB of model weights."
    Write-Info "Your 16 GB VRAM + 64 GB RAM combo can run all of them comfortably."
    Write-Host ""

    # Check if Ollama service is reachable
    $ollamaRunning = $false
    try {
        $resp = Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
        $ollamaRunning = $true
    } catch {}

    if (-not $ollamaRunning) {
        Write-Warn "Ollama service is not running. Starting it now..."
        Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
        Write-Ok "Ollama started in background"
    } else {
        Write-Ok "Ollama service is running"
    }

    # Model pull list
    $corModels = @(
        @{ id = "qwen2.5-coder:14b"; label = "Qwen Coder 14B  (coding, fast,  ~9 GB)";  fast = $true  },
        @{ id = "deepseek-r1:14b";   label = "DeepSeek R1 14B (reasoning,    ~9 GB)";   fast = $true  },
        @{ id = "qwen2.5:14b";       label = "Qwen2.5 14B     (general chat, ~9 GB)";   fast = $true  },
        @{ id = "qwen2.5-coder:32b"; label = "Qwen Coder 32B  (heavy coding, ~20 GB)";  fast = $false }
    )

    foreach ($m in $corModels) {
        if ($FastOnly -and -not $m.fast) {
            Write-Info "Skipping $($m.id) (use -FastOnly=\$false to include 32B models)"
            continue
        }
        Write-Host ""
        Write-Host "  ► Pulling $($m.label)" -ForegroundColor White
        & ollama pull $m.id
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Failed to pull $($m.id) — you can retry later with: ollama pull $($m.id)"
        } else {
            Write-Ok "$($m.id) ready"
        }
    }
} else {
    Write-Header "3 / 5  Skipping model downloads (-SkipModels)"
}

# ── 4. Build CLI (agent mode) ──────────────────────────────────────────────

Write-Header "4 / 5  Building OpenClaude CLI (agent mode)"

$distCli = Join-Path $PSScriptRoot "dist" "cli.mjs"

if (Test-Path $distCli) {
    Write-Ok "dist/cli.mjs already exists — skipping build."
    Write-Info "To force rebuild: bun run build"
} elseif ($SkipBuild) {
    Write-Warn "Skipping build (-SkipBuild flag). Agent mode will fall back to direct chat."
} elseif (Test-Cmd "bun") {
    Push-Location $PSScriptRoot
    try {
        # Install all npm dependencies first — required before any build attempt
        Write-Info "Running: bun install ..."
        bun install --frozen-lockfile 2>&1
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "bun install --frozen-lockfile failed, retrying without frozen flag..."
            bun install 2>&1
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Dependency install failed. Check your internet connection and try manually:"
            Write-Info "  cd $PSScriptRoot && bun install"
            Write-Warn "Agent mode will be unavailable until dependencies are installed."
        } else {
            Write-Ok "Dependencies installed"
            Write-Info "Running: bun run build ..."
            bun run build
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "CLI built → dist/cli.mjs"
            } else {
                Write-Warn "Build failed. Agent mode will be unavailable until build succeeds."
                Write-Info "Try: bun run build  (manually, to see the full error)"
            }
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Warn "Bun not found — skipping CLI build. Install Bun and run 'bun run build' to enable agent mode."
}

# ── 5. Summary ─────────────────────────────────────────────────────────────

Write-Header "5 / 5  Setup complete"
Write-Host ""
Write-Host "  To start the GUI, run:" -ForegroundColor White
Write-Host "    .\start-gui.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Then open your browser at:" -ForegroundColor White
Write-Host "    http://localhost:4891" -ForegroundColor Cyan
Write-Host ""
