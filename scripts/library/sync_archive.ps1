# Copies the files listed in build\library_sync\plan.csv to Google Drive and checks every copy (SHA-256).
# Adds new files, renames files whose verdict changed, never deletes anything.
param([string]$Target = 'G:\Мой диск\PawScreen')
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$work = Join-Path $repo 'build\library_sync'
$rows = @(Import-Csv -LiteralPath (Join-Path $work 'plan.csv') -Delimiter ';' -Encoding UTF8)
$drive = Split-Path $Target -Parent
if (-not (Test-Path -LiteralPath $drive)) { Write-Host "Google Drive folder not found: $drive. Start Google Drive and try again."; exit 1 }
[void][IO.Directory]::CreateDirectory($Target)
# what this script copied last time: hash -> path
$stateFile = Join-Path $work 'done.csv'
$old = @{}
if (Test-Path -LiteralPath $stateFile) { foreach ($r in Import-Csv -LiteralPath $stateFile -Delimiter ';' -Encoding UTF8) { $old[$r.dst] = $r.sha256 } }
$want = @{}; foreach ($r in $rows) { $want[$r.dst] = $true }
$free = @{}; foreach ($d in $old.Keys) { if (-not $want.ContainsKey($d)) { $free[$old[$d]] = $d } }
$n = 0; $copied = 0; $moved = 0; $same = 0; $bad = @(); $done = New-Object Collections.Generic.List[object]
foreach ($r in $rows) {
  $n++
  $src = Join-Path $repo ($r.src -replace '/', '\')
  $dst = Join-Path $Target ($r.dst -replace '/', '\')
  Write-Progress -Activity 'PawScreen archive' -Status "$n / $($rows.Count)" -PercentComplete (100 * $n / $rows.Count)
  try {
    if ((Test-Path -LiteralPath $dst) -and $old[$r.dst] -eq $r.sha256 -and (Get-Item -LiteralPath $dst).Length -eq [long]$r.bytes) { $same++ }
    else {
      [void][IO.Directory]::CreateDirectory((Split-Path $dst -Parent))
      $from = if ($free.ContainsKey($r.sha256)) { Join-Path $Target ($free[$r.sha256] -replace '/', '\') }
      if ($from -and (Test-Path -LiteralPath $from) -and -not (Test-Path -LiteralPath $dst)) { Move-Item -LiteralPath $from -Destination $dst; $moved++ }
      else { Copy-Item -LiteralPath $src -Destination $dst -Force; $copied++ }
      if ((Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLower() -ne $r.sha256) { throw 'the copy differs from the original' }
    }
    $done.Add([pscustomobject]@{ dst = $r.dst; sha256 = $r.sha256; bytes = $r.bytes })
  } catch { $bad += "$($r.dst): $($_.Exception.Message)" }
}
Write-Progress -Activity 'PawScreen archive' -Completed
$done | Export-Csv -LiteralPath $stateFile -Delimiter ';' -Encoding UTF8 -NoTypeInformation
$sum = "$(Get-Date -Format 'yyyy-MM-dd HH:mm') target=$Target files=$($rows.Count) copied=$copied moved=$moved same=$same failed=$($bad.Count)"
(@($sum) + $bad) | Set-Content -LiteralPath (Join-Path $work 'report.txt') -Encoding UTF8
Write-Host ''; Write-Host $sum
if ($bad.Count) { Write-Host 'Failed:'; $bad | Select-Object -First 20 | ForEach-Object { Write-Host "  $_" }; exit 1 }
Write-Host 'ALL FILES COPIED AND CHECKED'
