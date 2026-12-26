<#
Upload data, the exported model and its reports to the project's S3 bucket.

Usage (from the project root, after "terraform apply"):
  .\scripts\upload_to_s3.ps1
  .\scripts\upload_to_s3.ps1 -SkipData    # only the model and reports

Layout in the bucket:
  data/raw/...                              StatsBomb matches and events
  data/processed/snapshots.parquet          per-minute training data
  models/logreg/<version>/logreg_params.json
  models/logreg/<version>/metrics.json      test-set results for that version
  models/logreg/latest.txt                  name of the newest version

"aws s3 sync" only uploads files that changed, so running it again is quick.
#>
param([switch]$SkipData)

$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([scriptblock]$Command, [string]$What)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

$bucket = terraform "-chdir=infra/terraform" output -raw bucket
if ($LASTEXITCODE -ne 0 -or -not $bucket) { throw "terraform output 'bucket' missing: run terraform apply first" }
$s3 = "s3://$bucket"

if (-not $SkipData) {
    Write-Host "Syncing data/raw and data/processed to $s3/data (first run uploads ~300 MB)"
    Invoke-Checked { aws s3 sync data/raw "$s3/data/raw" --only-show-errors } "sync data/raw"
    Invoke-Checked { aws s3 sync data/processed "$s3/data/processed" --only-show-errors } "sync data/processed"
}

$model = "models/logreg_params.json"
if (-not (Test-Path $model)) { throw "$model not found: run python src/models/export_logreg.py first" }
$version = (Get-Content $model -Raw | ConvertFrom-Json).version
$prefix  = "$s3/models/logreg/$version"

Write-Host "Uploading model $version"
Invoke-Checked { aws s3 cp $model "$prefix/logreg_params.json" --only-show-errors } "upload model"
Invoke-Checked { aws s3 cp reports/metrics.json "$prefix/metrics.json" --only-show-errors } "upload metrics"

$tmp = New-TemporaryFile
Set-Content -Path $tmp -Value $version -NoNewline
Invoke-Checked { aws s3 cp $tmp "$s3/models/logreg/latest.txt" --only-show-errors } "update latest.txt"
Remove-Item $tmp

Write-Host "`nDone. Bucket contents:"
Invoke-Checked { aws s3 ls "$s3/" --recursive --summarize --human-readable | Select-Object -Last 3 } "list bucket"
Write-Host "Model: $prefix/logreg_params.json"
