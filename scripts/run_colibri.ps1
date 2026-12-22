param([int]$Ctx = 32768, [int]$Port = 18098, [string]$Tag = 'c32k')
$py = (Get-Command python).Source
$launcher = 'D:\project\mipmoe\tools\colibri\release\cuda\coli'
$args = @($launcher, 'serve',
  '--model', 'D:\project\mipmoe\tools\models\qwen4-colibri',
  '--ctx', "$Ctx", '--port', "$Port", '--gpu', 'auto')
$p = Start-Process -FilePath $py -ArgumentList $args -PassThru -WindowStyle Hidden `
  -WorkingDirectory 'D:\project\mipmoe\tools\colibri\release\cuda' `
  -RedirectStandardOutput "D:\project\mipmoe\benchmarks\results\colibri_${Tag}_stdout.log" `
  -RedirectStandardError  "D:\project\mipmoe\benchmarks\results\colibri_${Tag}_stderr.log"
Write-Output "colibri serve ctx=$Ctx port=$Port pid $($p.Id)"
