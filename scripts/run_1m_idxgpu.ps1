$env:LLAMA_IDX_ON_GPU = '1'
$env:Path = 'D:\project\mipmoe\tools\llama_src\build\bin;' + [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$py = (Get-Command python).Source
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 4
$a = @(
  '-m', $model, '--host', '127.0.0.1', '--port', '8087',
  '-c', '1048576', '-t', '8',
  '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
  '--cpu-moe', '--moe-cache-mib', '128',
  '-b', '256', '-ub', '128', '--flash-attn', 'on', '--no-webui', '-np', '1', '-nkvo'
)
$p = Start-Process -FilePath 'D:\project\mipmoe\tools\llama_src\build\bin\llama-server.exe' -ArgumentList $a -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\project\mipmoe\benchmarks\results\idx_gpu_1m_out.log' `
  -RedirectStandardError  'D:\project\mipmoe\benchmarks\results\idx_gpu_1m_err.log'
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Seconds 5
  try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8087/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { break } } catch {}
}
& $py scripts\measure_1m_port.py 8087 idx_on_gpu_nospec
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
