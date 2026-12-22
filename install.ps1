# Installs MipMoE: checks the toolchain and hardware, installs the package, runs doctor.
# -Check only verifies, it changes nothing.
param([switch]$Check)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "== MipMoE install =="
Write-Host "root: $root"

# python 3.10+
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "python not found on PATH (need >= 3.10)"
    exit 1
}
$ver = & python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
$ok = & python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Error "python $ver is too old (need >= 3.10)"
    exit 1
}
Write-Host "PASS python $ver"

# hardware detect, informational
$gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
if ($gpus) { foreach ($g in $gpus) { Write-Host ("gpu : {0}" -f $g.Name) } } else { Write-Host "gpu : not detected" }
$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
Write-Host ("ram : {0:N1} GiB" -f ($ram/1GB))

# model presence
$model = Join-Path $root "tools/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
if (Test-Path $model) { Write-Host "PASS model: $model" } else { Write-Host "WARN model not found, run the 1-click hub pull: $model" }

if ($Check) {
    Write-Host "check only, nothing installed"
    & python -m mipmoe doctor
    exit $LASTEXITCODE
}

& python -m pip install -e $root
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& python -m mipmoe doctor
exit $LASTEXITCODE
