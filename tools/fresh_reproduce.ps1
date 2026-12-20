<#
.SYNOPSIS
  Clone a ref into .scratch and run the reproduction check there, as a fresh reader would.
.DESCRIPTION
  Usage: powershell -NoProfile -File tools\fresh_reproduce.ps1 -Repo <clone source> -Ref <tag, branch or commit>
  Clones -Repo with git clone --no-local into .scratch\fresh-<timestamp> inside this repository, checks out -Ref,
  prints the cloned commit, the sha256 of its uv.lock and its Python version, runs uv sync --frozen --extra dev and
  docs/report/reproduce.py --skip-control in the clone, and ends with RESULT: REPRODUCED or RESULT: STOP and a reason.
  A passing run removes its clone; a stopped run keeps it for inspection.
#>
param(
  [Parameter(Mandatory = $true)][string]$Repo,
  [Parameter(Mandatory = $true)][string]$Ref
)
$ErrorActionPreference = "Stop"
Write-Host "fresh_reproduce: $Repo at $Ref"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$clone = Join-Path (Join-Path $root ".scratch") "fresh-$stamp"
function Stop-Run([string]$reason) { Write-Host "RESULT: STOP $reason"; exit 1 }

if ([System.IO.Directory]::Exists($clone)) { Stop-Run "clone folder $clone already exists" }
& git clone --no-local --quiet $Repo $clone
if ($LASTEXITCODE -ne 0) { Stop-Run "git clone exit $LASTEXITCODE" }
Set-Location -LiteralPath $clone
& git -c advice.detachedHead=false checkout --quiet $Ref
if ($LASTEXITCODE -ne 0) { Stop-Run "git checkout $Ref exit $LASTEXITCODE" }
$commit = (& git --no-pager rev-parse HEAD | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $commit) { Stop-Run "git rev-parse exit $LASTEXITCODE" }
Write-Host "commit $commit"
$lock = Join-Path $clone "uv.lock"
if (-not [System.IO.File]::Exists($lock)) { Stop-Run "uv.lock missing in the clone" }
Write-Host ("uv.lock sha256 " + (Get-FileHash -Algorithm SHA256 -LiteralPath $lock).Hash.ToLower())
& uv sync --frozen --extra dev
if ($LASTEXITCODE -ne 0) { Stop-Run "uv sync exit $LASTEXITCODE" }
$python = (& uv run --frozen python -V | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { Stop-Run "uv run python -V exit $LASTEXITCODE" }
Write-Host "python $python"
& uv run --frozen python docs/report/reproduce.py --skip-control
if ($LASTEXITCODE -ne 0) { Stop-Run "reproduce.py exit $LASTEXITCODE; clone kept at $clone" }
Set-Location -LiteralPath $root
Remove-Item -LiteralPath $clone -Recurse -Force
Write-Host "RESULT: REPRODUCED"
exit 0
