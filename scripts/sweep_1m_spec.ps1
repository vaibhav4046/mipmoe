$env:Path = [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
$py = (Get-Command python).Source
$model = 'D:\project\mipmoe\tools\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$out = 'D:\project\mipmoe\benchmarks\results\sweep_1m_spec.json'
$arms = @(
  @{ name = 'mtp_nmax2'; spec = 'draft-mtp'; nmax = '2' },
  @{ name = 'mtp_nmax4'; spec = 'draft-mtp'; nmax = '4' },
  @{ name = 'mtp_plus_ngram'; spec = 'draft-mtp,ngram-simple'; nmax = '3' }
)
$results = @()
foreach ($arm in $arms) {
  Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 5
  $a = @(
    '-m', $model, '--host', '127.0.0.1', '--port', '8087',
    '-c', '1048576', '-t', '8',
    '--cache-type-k', 'q4_0', '--cache-type-v', 'q4_0',
    '--cpu-moe', '--moe-cache-mib', '128',
    '-b', '256', '-ub', '128', '--flash-attn', 'on', '--no-webui', '-np', '1', '-nkvo',
    '--spec-type', $arm.spec, '--spec-draft-n-max', $arm.nmax
  )
  $p = Start-Process -FilePath 'llama-server' -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput "D:\project\mipmoe\benchmarks\results\1m_$($arm.name)_out.log" `
    -RedirectStandardError  "D:\project\mipmoe\benchmarks\results\1m_$($arm.name)_err.log"
  $ready = $false
  for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 5
    try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8087/health' -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch {}
  }
  if (-not $ready) { $results += @{ arm = $arm.name; error = 'server not ready' }; continue }
  $json = & $py -c @"
import httpx, time, json
m = r'$($model)'
t0 = time.perf_counter()
r = httpx.post('http://127.0.0.1:8087/v1/chat/completions', json={'model': m, 'messages': [{'role': 'user', 'content': 'The special verification code is PLATINUM-8842. Remember it. What is the code?'}], 'max_tokens': 192, 'temperature': 0.0}, timeout=1800)
el = time.perf_counter() - t0
d = r.json(); u = d.get('usage', {}); msg = d['choices'][0]['message']
txt = (msg.get('content') or '') + (msg.get('reasoning_content') or '')
print(json.dumps({'elapsed_s': round(el, 2), 'completion_tokens': u.get('completion_tokens'), 'tok_s': round(u.get('completion_tokens', 0) / el, 3), 'recalled': 'PLATINUM-8842' in txt}))
"@
  $results += @{ arm = $arm.name; spec = $arm.spec; nmax = $arm.nmax; result = ($json | ConvertFrom-Json) }
  Write-Output ($results[-1] | ConvertTo-Json -Compress)
}
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
@{ baseline_mtp_nmax3 = 1.214; arms = $results } | ConvertTo-Json -Depth 5 | Set-Content $out
Write-Output "Saved $out"
