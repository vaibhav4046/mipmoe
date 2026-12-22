foreach ($port in 8080,8081) {
  $c = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
  if ($c) { Write-Output ("port {0}: {1}" -f $port, ($c.State -join ',')) }
  else { Write-Output ("port {0}: free" -f $port) }
}
Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,CPU,@{n='RAM_MB';e={[math]::Round($_.WorkingSet64/1MB)}} | Format-Table -AutoSize | Out-String
