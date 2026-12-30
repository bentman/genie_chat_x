<#
.SYNOPSIS
    Installs, updates or uninstalls Genie Chat X.

.DESCRIPTION
    Downloads the latest commit of bentman/genie_chat_x (branch main) as an archive
    pinned to that exact commit and copies it into the install folder. No git is
    needed and no .git folder is created. A rerun on the same commit copies nothing.

    The install folder records the installed commit and the files it owns in
    .genie-install.json. Updates replace only those files; uninstall removes only
    those files. Other files, backend\.venv and your conversations and settings
    (stored separately in %LOCALAPPDATA%\GenieChatX) are always kept.

    The script then checks for native Python 3.10+ and this PC's model runtime:
    geniex.exe on ARM64 (Snapdragon X) or llama.exe on x64. Each missing item is
    offered separately and installed only after you agree.

.PARAMETER Install
    Install or update. This is the default when no switch is given.

.PARAMETER Uninstall
    Remove the files this script installed. Keeps backend\.venv, other files and user data.

.PARAMETER GenieHome
    Install folder. Alias: GENIE_HOME. Default: the GENIE_HOME environment variable
    if set, otherwise %LOCALAPPDATA%\Programs\GenieChatX.

.EXAMPLE
    irm https://raw.githubusercontent.com/bentman/genie_chat_x/main/install.ps1 | iex
    Installs Genie Chat X, or updates it when main has a newer commit.

.EXAMPLE
    .\install.ps1
    Installs or updates from a local copy of this script.

.EXAMPLE
    .\install.ps1 -WhatIf
    Shows what an install or update would do without changing anything.

.EXAMPLE
    .\install.ps1 -GENIE_HOME 'D:\Apps\GenieChatX'
    Installs into a custom folder.

.EXAMPLE
    .\install.ps1 -Uninstall -Confirm
    Removes the installed files after asking once.
#>
[CmdletBinding(SupportsShouldProcess, DefaultParameterSetName = 'Install')]
param(
    [Parameter(ParameterSetName = 'Install')]
    [switch]$Install,

    [Parameter(ParameterSetName = 'Uninstall', Mandatory)]
    [switch]$Uninstall,

    [Alias('GENIE_HOME')]
    [string]$GenieHome
)

& {
[CmdletBinding(SupportsShouldProcess, DefaultParameterSetName = 'Install')]
param(
    [Parameter(ParameterSetName = 'Install')]
    [switch]$Install,

    [Parameter(ParameterSetName = 'Uninstall', Mandatory)]
    [switch]$Uninstall,

    [Alias('GENIE_HOME')]
    [string]$GenieHome
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # progress display makes downloads very slow on 5.1
$cmdlet = $PSCmdlet
function Confirm-Step([string]$Target, [string]$Action) { if ($cmdlet) { $cmdlet.ShouldProcess($Target, $Action) } else { $true } }
function Confirm-YesNo([string]$Message, [string]$Caption) {
    if ($cmdlet) { return $cmdlet.ShouldContinue($Message, $Caption) }
    $Host.UI.PromptForChoice($Caption, $Message, [System.Management.Automation.Host.ChoiceDescription[]]@('&Yes', '&No'), 0) -eq 0
}

$Repo     = 'bentman/genie_chat_x'
$Branch   = 'main'
$Marker   = '.genie-install.json'
$Api      = @{ 'User-Agent' = 'GenieChatX-installer'; Accept = 'application/vnd.github+json' }
$IsWin    = [Environment]::OSVersion.Platform -eq 'Win32NT'
$LocalApp = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME 'AppData\Local' }
$DataDir  = Join-Path $LocalApp 'GenieChatX'

if (-not $GenieHome) { $GenieHome = if ($env:GENIE_HOME) { $env:GENIE_HOME } else { Join-Path $LocalApp 'Programs\GenieChatX' } }
function Get-Full([string]$p) { $f = [IO.Path]::GetFullPath($p); if ($f -eq [IO.Path]::GetPathRoot($f)) { $f } else { $f.TrimEnd('\', '/') } }
$GenieHome  = Get-Full $GenieHome
$MarkerPath = Join-Path $GenieHome $Marker

# Refuse folders where installing or removing could hit unrelated files.
$cmp = [StringComparison]::OrdinalIgnoreCase
$sep = [IO.Path]::DirectorySeparatorChar
foreach ($p in @([IO.Path]::GetPathRoot($GenieHome), $HOME, $LocalApp, (Join-Path $LocalApp 'Programs'), $env:ProgramFiles, $env:SystemRoot)) {
    if ($p -and [string]::Equals($GenieHome, (Get-Full $p), $cmp)) { throw "Choose a dedicated folder, not $GenieHome." }
}
$DataDir = Get-Full $DataDir
if ([string]::Equals($GenieHome, $DataDir, $cmp) -or $DataDir.StartsWith("$GenieHome$sep", $cmp) -or $GenieHome.StartsWith("$DataDir$sep", $cmp)) {
    throw "The install folder cannot be or contain your data folder ($DataDir)."
}
for ($d = $GenieHome; $d; $d = Split-Path $d -Parent) {
    if ((Test-Path -LiteralPath $d) -and ((Get-Item -LiteralPath $d -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "$d is a junction or link. Choose an install folder without links."
    }
}

function Test-Link([string]$p) {
    $i = Get-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
    [bool]($i -and ($i.Attributes -band [IO.FileAttributes]::ReparsePoint))
}

# Throws unless every path is a plain relative path inside GenieHome with no link anywhere below GenieHome.
function Assert-OwnedPaths([string[]]$Files) {
    if (Test-Link $MarkerPath) { throw "$MarkerPath is a link. Nothing was changed." }
    foreach ($rel in $Files) {
        if (-not $rel -or $rel.Contains(':') -or [IO.Path]::IsPathRooted($rel) -or ($rel -split '[\\/]' | Where-Object { $_ -in '', '.', '..' })) {
            throw "Unsafe path '$rel' in the install record or download. Nothing was changed."
        }
        $full = Get-Full (Join-Path $GenieHome $rel)
        if (-not $full.StartsWith("$GenieHome$sep", $cmp)) { throw "'$rel' is outside $GenieHome. Nothing was changed." }
        for ($d = $full; $d.Length -gt $GenieHome.Length; $d = Split-Path $d -Parent) {
            if (Test-Link $d) { throw "$d is a junction or link. Nothing was changed." }
        }
    }
}

# Reads the install record; its file list is validated before it is returned.
function Read-Marker {
    if (Test-Path -LiteralPath $MarkerPath -PathType Leaf) {
        try { $m = Get-Content -LiteralPath $MarkerPath -Raw | ConvertFrom-Json } catch { throw "$MarkerPath is unreadable. Remove it or choose another folder." }
        if (-not $m.PSObject.Properties['repo'] -or $m.repo -isnot [string] -or $m.repo -ne $Repo) {
            throw "$MarkerPath is not an install record for $Repo. Nothing was changed."
        }
        Assert-OwnedPaths @($m.files)
        return $m
    }
}

# Replaces the install record in one step, so it is never half written.
function Write-Marker([string]$Sha, [string]$State, [string[]]$Files) {
    $tmp = "$MarkerPath.$([guid]::NewGuid()).tmp"
    $json = [pscustomobject]@{ repo = $Repo; sha = $Sha; state = $State; installed = (Get-Date).ToString('o'); files = @($Files) } | ConvertTo-Json -Depth 3
    $stream = [IO.File]::Open($tmp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        try {
            # Keep the UTF-8 BOM for Windows PowerShell 5.1.
            $bytes = [Text.Encoding]::UTF8.GetBytes([char]0xFEFF + $json)
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
        if (Test-Path -LiteralPath $MarkerPath) { [IO.File]::Replace($tmp, $MarkerPath, [NullString]::Value) }
        else { [IO.File]::Move($tmp, $MarkerPath) }
    } finally { [IO.File]::Delete($tmp) }
}

# Removes owned files only, then folders this left empty; never anything else. Callers validate and confirm first.
function Remove-OwnedFiles([string[]]$Files) {
    foreach ($rel in $Files) {
        $p = Join-Path $GenieHome $rel
        if (Test-Path -LiteralPath $p -PathType Leaf) { Remove-Item -LiteralPath $p -Force }
    }
    foreach ($rel in $Files | ForEach-Object { Split-Path $_ -Parent } | Where-Object { $_ } | Sort-Object -Unique | Sort-Object Length -Descending) {
        for ($d = Join-Path $GenieHome $rel; $d.Length -gt $GenieHome.Length; $d = Split-Path $d -Parent) {
            if (-not (Test-Path -LiteralPath $d -PathType Container) -or (Get-ChildItem -LiteralPath $d -Force | Select-Object -First 1)) { break }
            Remove-Item -LiteralPath $d -Force
        }
    }
}

function Install-App {
    if ($PSVersionTable.PSVersion.Major -lt 6) { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }

    # Pin to one commit so the archive cannot change between the check and the download.
    $sha = (Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/commits/$Branch" -Headers $Api -UseBasicParsing).sha
    if ("$sha" -notmatch '^[0-9a-f]{40}$') { throw "GitHub returned no valid commit for $Repo/$Branch." }
    Write-Host "Latest Genie Chat X commit: $sha"

    $old = Read-Marker
    $oldFiles = @(if ($old) { $old.files })
    $missing = @($oldFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $GenieHome $_) -PathType Leaf) })
    $pending = $old -and $old.PSObject.Properties['state'] -and $old.state -eq 'pending'
    if ($old -and $old.sha -eq $sha -and -not $pending -and -not $missing) { Write-Host "Already up to date in $GenieHome."; return }
    if (-not $old -and (Test-Path -LiteralPath $GenieHome) -and (Get-ChildItem -LiteralPath $GenieHome -Force | Where-Object Name -ne '.venv' | Select-Object -First 1)) {
        throw "$GenieHome already has files not installed by this script. Choose an empty or new folder."
    }
    if (-not (Confirm-Step $GenieHome "Install Genie Chat X commit $($sha.Substring(0, 7))")) { return }

    $stage = Join-Path ([IO.Path]::GetTempPath()) "GenieChatX-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        $zip = Join-Path $stage 'src.zip'
        Invoke-WebRequest -Uri "https://api.github.com/repos/$Repo/zipball/$sha" -Headers $Api -OutFile $zip -UseBasicParsing
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $stage 'x')
        # GitHub archives hold one top folder named <owner>-<repo>-<short sha>.
        $root = @(Get-ChildItem -LiteralPath (Join-Path $stage 'x') -Directory)
        if ($root.Count -ne 1) { throw 'Unexpected archive layout; nothing was changed.' }
        $root = $root[0].FullName
        $files = @(Get-ChildItem -LiteralPath $root -Recurse -File -Force | ForEach-Object { $_.FullName.Substring($root.Length + 1).Replace('\', '/') } |
                   Where-Object { $_ -ne $Marker -and $_ -notmatch '(^|/)(\.git|\.venv)(/|$)' } | Sort-Object)
        if (-not $files) { throw 'The downloaded archive is empty; nothing was changed.' }

        # Never overwrite a file this script did not install.
        $clash = @($files | Where-Object { $oldFiles -notcontains $_ -and (Test-Path -LiteralPath (Join-Path $GenieHome $_)) })
        if ($clash) { throw "These files in $GenieHome were not installed by this script: $($clash -join ', '). Nothing was changed." }
        Assert-OwnedPaths $files

        # Record every file this run may create or remove before touching any, so the next run resumes an interrupted one.
        New-Item -ItemType Directory -Path $GenieHome -Force | Out-Null
        Write-Marker $sha 'pending' @(@($oldFiles) + @($files) | Sort-Object -Unique)

        foreach ($rel in $files) {
            $dest = Join-Path $GenieHome $rel
            New-Item -ItemType Directory -Path (Split-Path $dest -Parent) -Force | Out-Null
            Copy-Item -LiteralPath (Join-Path $root $rel) -Destination $dest -Force
        }
        # Remove files an earlier install owned that this commit no longer has.
        Remove-OwnedFiles @($oldFiles | Where-Object { $files -notcontains $_ })

        Write-Marker $sha 'complete' $files
        Write-Host "Installed $($files.Count) files to $GenieHome."
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Native OS architecture; the registry value is not changed by x64 emulation on ARM64.
function Get-Arch {
    $a = try { (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').PROCESSOR_ARCHITECTURE } catch { $env:PROCESSOR_ARCHITECTURE }
    if ("$a" -match 'ARM64') { 'arm64' } else { 'x64' }
}

# Native Python 3.10+ matching the OS (the app refuses emulated Python); skips the Store alias stub.
function Find-Python([string]$Arch) {
    $want = if ($Arch -eq 'arm64') { 'ARM64' } else { 'AMD64' }
    $c = @(foreach ($v in '313', '312', '311', '310') {
        Join-Path $LocalApp "Programs\Python\Python$v\python.exe"
        Join-Path $LocalApp "Programs\Python\Python$v-arm64\python.exe"
        if ($env:ProgramFiles) { Join-Path $env:ProgramFiles "Python$v\python.exe" }
    }) + @(Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue | Where-Object Source -notmatch '\\WindowsApps\\' | ForEach-Object Source)
    foreach ($exe in $c | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -Unique) {
        $v = (& { $ErrorActionPreference = 'Continue'; & $exe -c 'import sys,platform;print(sys.version_info[0],sys.version_info[1],platform.machine().upper())' 2>$null } | Out-String).Trim() -split '\s+'
        if ($LASTEXITCODE -eq 0 -and $v.Count -eq 3 -and $v[0] -eq '3' -and [int]$v[1] -ge 10 -and $v[2] -eq $want) { return $exe }
    }
}

function Find-Geniex {
    foreach ($p in @((Get-Command geniex.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source), (Join-Path $LocalApp 'GenieX CLI\geniex.exe'))) {
        if ($p -and (Test-Path -LiteralPath $p)) {
            $exitCode = & { $ErrorActionPreference = 'Continue'; & $p --help *> $null; $LASTEXITCODE }
            if ($exitCode -eq 0) { return $p }
        }
    }
}

# Same search order as backend/app/environment_runtime.py; validates PE machine (0xAA64 arm64, 0x8664 x64).
function Find-Llama([string]$Arch = 'x64') {
    $wantMachine = if ($Arch -eq 'arm64') { 0xAA64 } else { 0x8664 }
    $cfg = Join-Path $DataDir 'runtime_config.json'
    $c = @()
    if (Test-Path -LiteralPath $cfg) { try { $c += (Get-Content -LiteralPath $cfg -Raw | ConvertFrom-Json).llamaServerPath } catch { } }
    $c += $env:LLAMA_PATH, $env:LLAMA_SERVER_PATH
    foreach ($cmdName in 'llama-server.exe', 'llama.exe') {
        $c += Get-Command $cmdName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
    }
    $c += Join-Path $LocalApp 'Microsoft\WinGet\Links\llama-server.exe'
    $wgPkgs = Join-Path $LocalApp 'Microsoft\WinGet\Packages'
    if (Test-Path -LiteralPath $wgPkgs) {
        $c += Get-ChildItem -LiteralPath $wgPkgs -Directory -Filter 'ggml.llamacpp*' -ErrorAction SilentlyContinue |
              ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue } |
              Select-Object -ExpandProperty FullName
    }
    $c += Join-Path $LocalApp 'Microsoft\WindowsApps\llama-server.exe'
    $c += Join-Path $LocalApp 'Microsoft\WindowsApps\llama.exe'
    foreach ($sub in 'runtimes\llama-cuda', 'runtimes\llama-opencl', 'runtimes\llama-cpu', 'runtimes') {
        foreach ($b in $DataDir, $GenieHome) {
            $c += Join-Path $b "$sub\llama-server.exe"
            $c += Join-Path $b "$sub\llama.exe"
        }
    }
    foreach ($p in $c | Where-Object { $_ } | ForEach-Object { "$_".Trim() } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -Unique) {
        $fs = [IO.File]::OpenRead($p)
        try { $br = New-Object IO.BinaryReader($fs); $fs.Position = 0x3C; $fs.Position = $br.ReadInt32() + 4; $machine = $br.ReadUInt16() } catch { $machine = 0 } finally { $fs.Dispose() }
        if ($machine -ne $wantMachine) { Write-Warning "Ignoring $p (not an $Arch program)."; continue }
        $isServer = ([IO.Path]::GetFileName($p)).ToLowerInvariant() -eq 'llama-server.exe'
        # Windows PowerShell 5.1 treats llama's version on stderr as an error.
        $exitCode = & { $ErrorActionPreference = 'Continue'; if ($isServer) { & $p --version *> $null } else { & $p serve --version *> $null }; $LASTEXITCODE }
        if ($exitCode -eq 0) { return $p }
        Write-Warning "Ignoring $p ('--version' failed)."
    }
}

# Offers one missing prerequisite. -WhatIf skips it; ShouldContinue asks even with -Confirm:$false.
function Request-Prereq([string]$Name, [string]$Why, [string]$Command, [scriptblock]$Action) {
    Write-Host "$Name is missing."
    if (-not (Confirm-Step $Name "Install with: $Command")) { return $false }
    if (-not (Confirm-YesNo "$Why`nCommand: $Command" "Install $Name now?")) { Write-Host "Skipped $Name. Install it later and run this script again."; return $false }
    & $Action
    $env:Path = (@([Environment]::GetEnvironmentVariable('Path', 'Machine'), [Environment]::GetEnvironmentVariable('Path', 'User')) | Where-Object { $_ }) -join ';'
    return $true
}

function Test-Prereqs {
    if (-not $IsWin) { Write-Warning 'Prerequisite checks run on Windows only; skipped.'; return }
    $arch = Get-Arch
    Write-Host "Windows architecture: $arch"
    $winget = {
        param($Id)
        if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) { Write-Warning 'WinGet was not found. Install "App Installer" from the Microsoft Store.'; return }
        & winget.exe install --id $Id --exact --source winget --architecture $arch --scope user --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) { Write-Warning "winget exited with code $LASTEXITCODE for $Id." }
    }

    if ($py = Find-Python $arch) { Write-Host "Python: $py" }
    elseif (Request-Prereq 'Python 3.13' "Needed to run Genie Chat X ($arch build, for your user only)." `
            "winget install --id Python.Python.3.13 --exact --source winget --architecture $arch --scope user" { & $winget 'Python.Python.3.13' }) {
        if ($py = Find-Python $arch) { Write-Host "Python: $py" } else { Write-Warning 'Python is still not found. Open a new terminal and run this script again.' }
    }

    if ($arch -eq 'arm64') {
        if ($gx = Find-Geniex) { Write-Host "GenieX: $gx" }
        elseif (Request-Prereq 'Qualcomm GenieX CLI' 'Runs models on the Snapdragon X NPU (default ARM64 runtime). Needs current Qualcomm drivers (not installed here).' `
                'winget install --id Qualcomm.GenieX.CLI --exact --source winget --architecture arm64 --scope user' { & $winget 'Qualcomm.GenieX.CLI' }) {
            if ($gx = Find-Geniex) { Write-Host "GenieX: $gx" } else { Write-Warning 'geniex.exe still does not run. Check the Qualcomm drivers and README.md.' }
        }
        if ($ll = Find-Llama 'arm64') { Write-Host "llama-server.exe (ARM64): $ll" }
        elseif (Request-Prereq 'llama.cpp (ggml.llamacpp ARM64)' 'Optional parallel ARM64 runtime for Adreno OpenCL GPU / CPU via standalone llama-server.exe.' `
                'winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user' { & $winget 'ggml.llamacpp' }) {
            if ($ll = Find-Llama 'arm64') { Write-Host "llama-server.exe (ARM64): $ll" } else { Write-Warning 'llama-server.exe is still not found. Open a new terminal or check README.md.' }
        }
    } else {
        if ($ll = Find-Llama 'x64') { Write-Host "llama.exe: $ll" }
        elseif (Request-Prereq 'llama.exe (llama.app)' ('Runs models on an NVIDIA GPU (CUDA) or the CPU. It stages files in %LOCALAPPDATA%\llama-app and installs ' +
                '%LOCALAPPDATA%\Microsoft\WindowsApps\llama.exe. For CUDA, update the NVIDIA driver and CUDA Toolkit first; otherwise it uses Vulkan or CPU.') `
                'irm https://llama.app/install.ps1 | iex' {
                    # Child process, so the upstream script's exit cannot end this one.
                    & (Get-Process -Id $PID).Path -NoProfile -ExecutionPolicy Bypass -Command 'irm https://llama.app/install.ps1 | iex' }) {
            if ($ll = Find-Llama) { Write-Host "llama.exe: $ll" } else { Write-Warning 'llama.exe is still not found. See README.md (Windows x64).' }
        }
    }
}

if ($Uninstall -or ($cmdlet -and $cmdlet.ParameterSetName -eq 'Uninstall')) {
    $m = Read-Marker
    if (-not $m) { Write-Host "No Genie Chat X install recorded in $GenieHome; nothing removed."; return }
    # One decision for the whole removal; the record is deleted only after every owned file is gone.
    if (-not (Confirm-Step $GenieHome "Uninstall Genie Chat X ($(@($m.files).Count) files)")) { return }
    Remove-OwnedFiles @($m.files)
    Remove-Item -LiteralPath $MarkerPath -Force
    if (-not (Get-ChildItem -LiteralPath $GenieHome -Force | Select-Object -First 1)) { Remove-Item -LiteralPath $GenieHome -Force }
    Write-Host "Done. Kept backend\.venv, other files, and your conversations and settings in $DataDir."
} else {
    Install-App
    Test-Prereqs
    Write-Host "Start Genie Chat X with: $(Join-Path $GenieHome 'GenieChatX.cmd')"
}
} @PSBoundParameters
