param([string]$SpecType = 'ngram-simple', [string]$OutTag = 'ngram')
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 4
$args = @(
  '-m', $model,
  '--host', '127.0.0.1', '--port', '8083',
  '-c', '131072',
  '-t', '8',
  '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
  '--cpu-moe', '--moe-cache-mib', '2048',
  '-b', '1024', '-ub', '512',
  '--jinja',
  '--spec-type', $SpecType
)
$p = Start-Process -FilePath 'llama-server' -ArgumentList $args -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput "D:\project\mipmoe\benchmarks\results\llama_128k_${OutTag}_stdout.log" `
  -RedirectStandardError  "D:\project\mipmoe\benchmarks\results\llama_128k_${OutTag}_stderr.log"
Write-Output "llama-server 128k spec=$SpecType pid $($p.Id)"
