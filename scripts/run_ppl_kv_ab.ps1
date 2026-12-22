param([string]$KvType = 'f16', [string]$Tag = 'f16')
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$args = @(
  '-m', $model,
  '-f', 'D:\project\mipmoe\benchmarks\results\ppl_corpus.txt',
  '-c', '2048', '-t', '8',
  '--cpu-moe', '--moe-cache-mib', '3072',
  '-ctk', $KvType, '-ctv', $KvType,
  '-fa', 'on'
)
& llama-perplexity @args 2>&1 | Tee-Object -FilePath "D:\project\mipmoe\benchmarks\results\ppl_kv_${Tag}.log" | Select-Object -Last 6
