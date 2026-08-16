param(
    [switch]$NoBrowser,
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $ProjectRoot

function Find-ProjectPython {
    $commands = @(
        @{ File = "py"; Prefix = @("-3") },
        @{ File = "python"; Prefix = @() },
        @{ File = (Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"); Prefix = @() }
    )
    foreach ($candidate in $commands) {
        try {
            if (-not (Get-Command $candidate.File -ErrorAction SilentlyContinue)) { continue }
            & $candidate.File @($candidate.Prefix) -c "import sys; assert (3, 10) <= sys.version_info < (3, 13)" 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        } catch { continue }
    }
    throw "Python 3.10, 3.11, or 3.12 was not found. Install a supported Python and enable PATH or Python Launcher."
}

$Python = Find-ProjectPython
$Arguments = @("scripts/start_dashboard.py", "--port", "$Port")
if ($NoBrowser) { $Arguments += "--no-browser" }
& $Python.File @($Python.Prefix) @Arguments
if ($LASTEXITCODE -ne 0) { throw "The dashboard launcher exited with code $LASTEXITCODE." }
