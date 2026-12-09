[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectRoot,
    [Parameter(Mandatory = $true)]
    [string]$PythonPath,
    [string]$ServiceName = "PaleoAST Agent MCP",
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this installer from an elevated PowerShell session."
}

$project = (Resolve-Path -LiteralPath $ProjectRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $project "project.json") -PathType Leaf)) {
    throw "ProjectRoot must contain project.json."
}
$python = (Resolve-Path -LiteralPath $PythonPath).Path
if ((Split-Path -Leaf $python) -ine "python.exe") {
    throw "PythonPath must point to python.exe from an environment with paleoast[agent] installed."
}
if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
    throw "A service named '$ServiceName' already exists."
}

# LocalService is a built-in low-privilege account. Grant it modify access only
# to the bound project; the service itself listens on loopback and stores no
# credentials. Use an authenticated reverse proxy for remote access.
$serviceAccount = "NT AUTHORITY\LocalService"
$serviceSid = New-Object Security.Principal.SecurityIdentifier("S-1-5-19")
$acl = Get-Acl -LiteralPath $project
$rule = New-Object Security.AccessControl.FileSystemAccessRule(
    $serviceSid,
    [Security.AccessControl.FileSystemRights]::Modify,
    ([Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit),
    [Security.AccessControl.PropagationFlags]::None,
    [Security.AccessControl.AccessControlType]::Allow
)
$acl.AddAccessRule($rule)
Set-Acl -LiteralPath $project -AclObject $acl

$serverArgs = @(
    "-m", "paleoast_agent.mcp",
    "--project", $project,
    "--transport", "streamable-http",
    "--host", "127.0.0.1",
    "--port", $Port.ToString([Globalization.CultureInfo]::InvariantCulture),
    "--allowed-host", "127.0.0.1:$Port",
    "--allowed-host", "localhost:$Port",
    "--allowed-origin", "http://127.0.0.1:$Port",
    "--allowed-origin", "http://localhost:$Port"
)
$quotedArgs = ($serverArgs | ForEach-Object { '"' + $_ + '"' }) -join " "
$binaryPath = '"' + $python + '" ' + $quotedArgs

& sc.exe create $ServiceName binPath= $binaryPath start= auto obj= $serviceAccount
if ($LASTEXITCODE -ne 0) { throw "sc.exe create failed with exit code $LASTEXITCODE." }
& sc.exe description $ServiceName "PaleoAST MCP Agent (loopback HTTP; use an authenticated reverse proxy for remote access)."
if ($LASTEXITCODE -ne 0) { throw "sc.exe description failed with exit code $LASTEXITCODE." }
& sc.exe failure $ServiceName reset= 86400 actions= restart/5000/restart/10000/restart/30000
if ($LASTEXITCODE -ne 0) { throw "sc.exe failure failed with exit code $LASTEXITCODE." }

Start-Service -Name $ServiceName
Write-Host "Installed and started '$ServiceName' on 127.0.0.1:$Port."
