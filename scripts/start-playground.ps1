<#
.SYNOPSIS
  Start the Disease Classification Research Playground (local, research use only).

.DESCRIPTION
  Builds the web interface if needed, then runs the local server (python -m app.api) on localhost.
  The server uses the saved serving models; nothing is retrained and nothing is written to disk.

.PARAMETER Port
  Port to listen on. Default 8000.

.PARAMETER Rebuild
  Rebuild the web interface even if app\web\dist already exists.

.PARAMETER OpenBrowser
  Open the playground in the default browser once the server answers.

.EXAMPLE
  .\scripts\start-playground.ps1 -OpenBrowser
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$Rebuild,
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$web = Join-Path $repo 'app\web'

function Fail([string]$message) {
    Write-Host "ERROR: $message" -ForegroundColor Red
    exit 1
}

$python = $null
foreach ($candidate in @((Join-Path $repo '.venv\Scripts\python.exe'), (Join-Path $repo '.venv/bin/python'))) {
    if (Test-Path $candidate) { $python = $candidate; break }
}
if (-not $python) {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if ($found) { $python = $found.Source }
}
if (-not $python) { Fail 'Python was not found. Create the virtual environment first (see README.md).' }

Push-Location $repo
try {
    & $python -c "import fastapi, uvicorn, joblib, sklearn" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Fail "Python packages are missing. Run: $python -m pip install -r requirements-app.txt"
    }

    $index = Join-Path $web 'dist\index.html'
    if ($Rebuild -or -not (Test-Path $index)) {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            Fail 'Node.js 20.19 or newer (with npm) is required to build the web interface once.'
        }
        Push-Location $web
        try {
            if (-not (Test-Path (Join-Path $web 'node_modules'))) {
                Write-Host 'Installing web interface dependencies (first run only)...'
                npm ci
                if ($LASTEXITCODE -ne 0) { Fail 'npm ci failed.' }
            }
            Write-Host 'Building the web interface...'
            npm run build
            if ($LASTEXITCODE -ne 0) { Fail 'The web interface build failed.' }
        }
        finally {
            Pop-Location
        }
    }

    $url = "http://127.0.0.1:$Port/"
    if ($OpenBrowser) {
        $null = Start-Job -ScriptBlock {
            param($healthUrl, $pageUrl)
            for ($attempt = 0; $attempt -lt 120; $attempt++) {
                try {
                    $null = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
                    Start-Process $pageUrl
                    return
                }
                catch {
                    Start-Sleep -Milliseconds 500
                }
            }
        } -ArgumentList "${url}api/health", $url
    }

    Write-Host "Starting the playground at $url (press Ctrl+C to stop)"
    & $python -m app.api --port $Port
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
