param([double]$Share = 1.0, [string]$Tag = 'cpu100')
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$py = (Get-Command python).Source
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 4
$a = @(
  '-m', $model, '--host', '127.0.0.1', '--port', '8087',
  '-c', '1048576', '-t', '8',
  '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
  '--cpu-moe', '--moe-cache-mib', '128', '--moe-cache-cpu-share', "$Share",
  '-b', '256', '-ub', '128', '--flash-attn', 'on', '--no-webui', '-np', '1', '-nkvo'
)
$p = Start-Process -FilePath 'llama-server' -ArgumentList $a -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput "D:\project\mipmoe\benchmarks\results\1m_$Tag`_out.log" `
  -RedirectStandardError  "D:\project\mipmoe\benchmarks\results\1m_$Tag`_err.log"
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Seconds 5
  try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8087/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {}
}
if (-not $ready) { Write-Output "server not ready (share=$Share)"; Get-Content "D:\project\mipmoe\benchmarks\results\1m_$Tag`_err.log" -Tail 5; exit 1 }
& $py scripts\measure_1m_port.py 8087 $Tag
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
