# Verify the PaleoAST MCP server against every supported harness client.
#
# Runs `paleoast-agent verify-client --client <id> --project <path>` for each
# client, collects the JSON results, and exits non-zero if any client fails.
#
# Usage:
#   ./scripts/verify_all_harnesses.ps1 --project C:/path/to/project
#   ./scripts/verify_all_harnesses.ps1 --project C:/path/to/project --client claude-code

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Project,

    [Parameter(Mandatory = $false)]
    [string]$Client
)

$ErrorActionPreference = "Stop"

$AllClients = @(
    "claude-code",
    "codex",
    "workbuddy",
    "minimax-code",
    "cursor",
    "vscode",
    "claude-desktop"
)

$clients = if ($Client) { @($Client) } else { $AllClients }

$results = @()
$failed = $false

foreach ($id in $clients) {
    Write-Host "==> verify-client $id" -ForegroundColor Cyan
    $json = & paleoast-agent verify-client --client $id --project $Project 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $json) {
        Write-Host "    command failed (exit $LASTEXITCODE)" -ForegroundColor Red
        $failed = $true
        $results += [pscustomobject]@{
            client   = $id
            verified = $false
            error    = "verify-client exited with code $LASTEXITCODE"
        }
        continue
    }

    try {
        $result = $json | ConvertFrom-Json
    }
    catch {
        Write-Host "    invalid JSON: $_" -ForegroundColor Red
        $failed = $true
        $results += [pscustomobject]@{
            client   = $id
            verified = $false
            error    = "invalid JSON: $_"
        }
        continue
    }

    $ok = [bool]$result.verified
    if (-not $ok) { $failed = $true }
    $results += [pscustomobject]@{
        client         = $id
        verified       = $ok
        tools          = $result.tools
        server_version = $result.server_version
        error          = $result.error
    }
    $status = if ($ok) { "OK" } else { "FAIL" }
    $color = if ($ok) { "Green" } else { "Red" }
    Write-Host "    $status ($($result.server_version))" -ForegroundColor $color
    if ($result.error) { Write-Host "    error: $($result.error)" -ForegroundColor Red }
}

Write-Host ""
Write-Host "=== Summary ===" -ForegroundColor Cyan
$results | Format-Table client, verified, server_version, error -AutoSize | Out-String | Write-Host

if ($failed) {
    Write-Host "One or more clients failed verification." -ForegroundColor Red
    exit 1
}
Write-Host "All clients verified." -ForegroundColor Green
exit 0
