param([string]$ModelPath = 'D:\project\mipmoe\benchmarks\results\reap_traffic\Qwen4-35B-A3B-REAP128-UD-IQ2_XXS-00001-of-00002.gguf',
      [string]$Tag = 'traffic128')
$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$args = @(
  '-m', $ModelPath,
  '-f', 'D:\project\mipmoe\benchmarks\results\ppl_corpus.txt',
  '-c', '2048', '-t', '8',
  '--cpu-moe', '--moe-cache-mib', '3072',
  '-ctk', 'f16', '-ctv', 'f16',
  '-fa', 'on'
)
& llama-perplexity @args 2>&1 | Tee-Object -FilePath "D:\project\mipmoe\benchmarks\results\ppl_kv_${Tag}.log" | Select-Object -Last 4
