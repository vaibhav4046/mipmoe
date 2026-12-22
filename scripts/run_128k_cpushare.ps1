param([double]$Share = 1.0, [string]$Tag = '128k_cpu100')
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$py = (Get-Command python).Source
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 4
$a = @(
  '-m', $model, '--host', '127.0.0.1', '--port', '8083',
  '-c', '131072', '-t', '8',
  '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
  '--cpu-moe', '--moe-cache-mib', '2048', '--moe-cache-cpu-share', "$Share",
  '-b', '1024', '-ub', '512', '--jinja'
)
$p = Start-Process -FilePath 'llama-server' -ArgumentList $a -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput "D:\project\mipmoe\benchmarks\results\$Tag`_out.log" `
  -RedirectStandardError  "D:\project\mipmoe\benchmarks\results\$Tag`_err.log"
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Seconds 5
  try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8083/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {}
}
if (-not $ready) { Write-Output 'server not ready'; Get-Content "D:\project\mipmoe\benchmarks\results\$Tag`_err.log" -Tail 5; exit 1 }
& $py -c "import sys; sys.path.insert(0,'benchmarks'); import bench_llama_sustained as b; from pathlib import Path; b.OUT=Path('benchmarks/results/llama_${Tag}_sustained.json'); b.main()"
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
