$wsl = 'C:\Windows\System32\wsl.exe'
$arg = '-d Ubuntu-24.04 bash /mnt/d/project/apex_harness/scripts/wsl_engine_1m_mmapexp.sh'
$p = Start-Process -FilePath $wsl -ArgumentList $arg -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\project\apex\benchmarks\results\wsl_1m_stdout.log' `
  -RedirectStandardError  'D:\project\apex\benchmarks\results\wsl_1m_stderr.log'
Write-Output "started pid $($p.Id)"
