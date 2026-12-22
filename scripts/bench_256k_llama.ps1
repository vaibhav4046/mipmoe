$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 4
$args = @(
  '-m', $model, '--host', '127.0.0.1', '--port', '8086',
  '-c', '262144', '-t', '8',
  '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
  '--cpu-moe', '--moe-cache-mib', '1024',
  '-b', '256', '-ub', '128', '--flash-attn', 'on', '--no-webui', '-np', '1'
)
$p = Start-Process -FilePath 'llama-server' -ArgumentList $args -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\project\mipmoe\benchmarks\results\llama_256k_stdout.log' `
  -RedirectStandardError  'D:\project\mipmoe\benchmarks\results\llama_256k_stderr.log'
Write-Output "llama 256K pid $($p.Id)"
