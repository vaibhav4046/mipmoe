$py = (Get-Command python).Source
$p = Start-Process -FilePath $py -ArgumentList 'benchmarks/bench_live_1m.py' `
  -WorkingDirectory 'D:\project\mipmoe' -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\project\mipmoe\benchmarks\results\bench_1m_stdout.log' `
  -RedirectStandardError  'D:\project\mipmoe\benchmarks\results\bench_1m_stderr.log'
Write-Output "bench pid $($p.Id)"
