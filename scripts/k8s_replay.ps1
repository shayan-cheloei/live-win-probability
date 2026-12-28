<#
Replay matches into the Kafka running in the kind cluster, as a Kubernetes Job.

Usage, from the project root (after k8s_up.ps1):
  .\scripts\k8s_replay.ps1                                   # El Clasico at 60x
  .\scripts\k8s_replay.ps1 -ReplayArgs "--random-test 3"     # 3 matches at once
  .\scripts\k8s_replay.ps1 -ReplayArgs "--match-id 3754097 --speed 120"
  .\scripts\k8s_replay.ps1 -ValuesFile values-eks.yaml        # on the EKS cluster

Watch the forecasts in a second window:
  kubectl logs -n winprob -f deploy/winprob-win-prob-predictor

The Job is rendered from the Helm chart (templates/replay-job.yaml) with the
same image and settings as the running release, so there is one definition.
#>
param([string]$ReplayArgs = "", [string]$ValuesFile = "values-kind.yaml")

$ErrorActionPreference = "Stop"
$Namespace = "winprob"
$Release   = "winprob"
$Chart     = "deploy/helm/win-prob"

function Invoke-Checked {
    param([scriptblock]$Command, [string]$What)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

$json = helm get values $Release -n $Namespace -o json
if ($LASTEXITCODE -ne 0) { throw "release '$Release' not found: run .\scripts\k8s_up.ps1 first" }
$vals = ($json -join "") | ConvertFrom-Json

# same image as the running release (ECR on EKS, the locally loaded one on kind)
$repo = if ($vals.image.stream.repository) { $vals.image.stream.repository } else { "live-win-prob/stream" }
$name = "replay-" + (Get-Date -Format "MMdd-HHmmss")
$outDir = Join-Path ([IO.Path]::GetTempPath()) $name
# Render the whole chart into a folder and apply only the job file. (Helm's
# --show-only can fail to match paths on Windows, so it is not used.)
Invoke-Checked {
    helm template $Release $Chart --namespace $Namespace `
        -f "$Chart/$ValuesFile" `
        --set "image.stream.repository=$repo" `
        --set "image.stream.tag=$($vals.image.stream.tag)" `
        --set "replay.dataUri=$($vals.replay.dataUri)" `
        --set "replay.run=true" --set "replay.name=$name" --set "replay.args=$ReplayArgs" `
        --output-dir $outDir | Out-Null
} "helm template"

$jobFile = Join-Path $outDir "win-prob\templates\replay-job.yaml"
if (-not (Test-Path $jobFile)) {
    throw "the replay job was not rendered (looked for $jobFile); check that the chart contains templates\replay-job.yaml"
}
Invoke-Checked { kubectl apply -n $Namespace -f $jobFile } "kubectl apply"
Remove-Item $outDir -Recurse -Force

Write-Host "Waiting for the replay pod to start..."
kubectl wait -n $Namespace --for=condition=Ready pod -l "job-name=$name" --timeout=120s | Out-Null
Invoke-Checked { kubectl logs -n $Namespace -f "job/$name" } "kubectl logs"
