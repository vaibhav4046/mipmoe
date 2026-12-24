# Installs Apex for the current user, then runs `apex setup`.
#
#   powershell -c "irm https://raw.githubusercontent.com/vaibhav4046/mipmoe/main/install.ps1 | iex"
#   .\install.ps1            in a copy of the repository: installs that copy
#   .\install.ps1 -Check     only checks this computer, changes nothing
#
# It changes only your user profile:
#   ~\.apex\app    the program, when you do not run this from a copy of the repository
#   ~\.apex\venv   its own Python packages
#   ~\.apex\bin    apex.exe; the script asks before it adds this folder to your PATH
# To remove Apex: `apex disconnect <tool>` for each connected tool, delete ~\.apex, and take the folder out of your PATH.
param([switch]$Check, [switch]$Yes)

function Install-Apex([string]$ScriptFolder, [bool]$CheckOnly, [bool]$AcceptAll) {
    $ErrorActionPreference = 'Stop'
    $repo = 'https://github.com/vaibhav4046/mipmoe'
    $base = Join-Path $HOME '.apex'
    $isCopy = $ScriptFolder -and (Test-Path (Join-Path $ScriptFolder 'apex_harness\cli.py'))
    $app = if ($isCopy) { $ScriptFolder } else { Join-Path $base 'app' }

    Write-Host "== Apex install =="
    Write-Host "program folder: $app"

    # Python 3.10 or newer, or uv, which brings its own Python
    $python = $null
    foreach ($name in 'python', 'python3', 'py') {
        if (-not (Get-Command $name -ErrorAction SilentlyContinue)) { continue }
        # the Microsoft Store placeholder exists but does not run
        $version = try { & $name -c "import sys; print('%d.%d.%d' % sys.version_info[:3] if sys.version_info >= (3, 10) else '')" 2>$null } catch { $null }
        if ($LASTEXITCODE -eq 0 -and $version) { $python = $name; Write-Host "PASS Python $version"; break }
    }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $python -and $uv) { Write-Host "PASS uv: it provides Python" }
    if (-not $python -and -not $uv) {
        Write-Host "FAIL Python 3.10 or newer was not found."
        Write-Host "     Install it with:  winget install Python.Python.3.13"
        Write-Host "     Then open a new terminal and run this script again."
        return 1
    }

    $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
    if ($gpus) { foreach ($gpu in $gpus) { Write-Host "gpu : $($gpu.Name)" } } else { Write-Host "gpu : not detected" }
    Write-Host ("ram : {0:N1} GiB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB))

    if ($CheckOnly) {
        Write-Host "check only, nothing installed"
        if (-not $isCopy -or -not $python) { return 0 }
        Push-Location $app
        try { & $python -m apex_harness doctor | Out-Host; return $LASTEXITCODE } finally { Pop-Location }
    }

    if (-not $isCopy) {
        if (Get-Command git -ErrorAction SilentlyContinue) {
            if (Test-Path (Join-Path $app '.git')) { git -C $app pull --ff-only | Out-Host } else { git clone --depth 1 $repo $app | Out-Host }
            if ($LASTEXITCODE) { Write-Host "FAIL git could not get $repo. Check the network and run this script again."; return 1 }
        } else {
            $temp = Join-Path ([IO.Path]::GetTempPath()) ("apex-" + [guid]::NewGuid())
            New-Item -ItemType Directory $temp | Out-Null
            try {
                [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
                Invoke-WebRequest "$repo/archive/refs/heads/main.zip" -OutFile "$temp\source.zip" -UseBasicParsing
                Expand-Archive "$temp\source.zip" "$temp\source"
                New-Item -ItemType Directory -Force $app | Out-Null
                # copied over the old files: models and results in the folder stay
                Copy-Item (Join-Path (Get-ChildItem "$temp\source" -Directory | Select-Object -First 1).FullName '*') $app -Recurse -Force
            } finally { Remove-Item $temp -Recurse -Force }
        }
    }

    $venv = Join-Path $base 'venv'
    $venvPython = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $venvPython)) {
        if ($python) { & $python -m venv $venv | Out-Host } else { & uv venv --python 3.13 $venv | Out-Host }
        if ($LASTEXITCODE) { Write-Host "FAIL the Python folder $venv could not be made."; return 1 }
    }
    if ($uv) { & uv pip install --python $venvPython -e $app | Out-Host } else { & $venvPython -m pip install --disable-pip-version-check -e $app | Out-Host }
    if ($LASTEXITCODE) { Write-Host "FAIL the packages could not be installed. Check the network and run this script again."; return 1 }

    # apex.exe knows its Python by its full path, so a copy works, and python.exe itself stays off your PATH
    $bin = Join-Path $base 'bin'
    New-Item -ItemType Directory -Force $bin | Out-Null
    Copy-Item (Join-Path $venv 'Scripts\apex.exe') $bin -Force
    $environment = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try {
        $path = [string]$environment.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
        if (($path -split ';') -notcontains $bin) {
            Write-Host "Connected tools and new terminals find the command 'apex' through your PATH."
            if ($AcceptAll -or (Read-Host "Add $bin to your PATH? [y/N]") -match '^(y|yes)$') {
                $environment.SetValue('Path', (@($path.TrimEnd(';'), $bin) | Where-Object { $_ }) -join ';', 'ExpandString')
                # this call tells running programs that the environment changed
                [Environment]::SetEnvironmentVariable('APEX_INSTALL_REFRESH', $null, 'User')
                Write-Host "Added. New terminals have the command."
            }
        }
    } finally { $environment.Close() }
    $env:Path = "$bin;$env:Path"

    $options = if ($AcceptAll) { @('--yes') } else { @() }
    & $venvPython -m apex_harness setup @options | Out-Host
    return $LASTEXITCODE
}

$folder = if ($MyInvocation.MyCommand.Path) { Split-Path -Parent $MyInvocation.MyCommand.Path } else { '' }
$code = Install-Apex $folder ([bool]$Check) ([bool]$Yes)
# `exit` would close the terminal of someone who used irm | iex
if ($folder) { exit $code }
