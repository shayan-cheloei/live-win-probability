<#
Create (or update) the local Kubernetes deployment on kind.

Usage, from the project root:
  .\scripts\k8s_up.ps1               # API serves the champion model from S3
  .\scripts\k8s_up.ps1 -BakedModel   # API uses the model file inside the image
  .\scripts\k8s_up.ps1 -SkipBuild    # redeploy without rebuilding images

Steps: create the kind cluster if needed, build both images and load them
into the cluster, store your AWS CLI credentials as a Kubernetes Secret (for
S3 access), then install or upgrade the Helm release and wait until every
pod is ready.
#>
param([switch]$BakedModel, [switch]$SkipBuild)

$ErrorActionPreference = "Stop"
$Cluster   = "winprob"
$Namespace = "winprob"
$Release   = "winprob"
$Chart     = "deploy/helm/win-prob"

function Invoke-Checked {
    param([scriptblock]$Command, [string]$What)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

function Invoke-Quiet {
    # Run a command whose error output is expected (e.g. "not found") and
    # return its output. In Windows PowerShell, redirecting a program's error
    # output while $ErrorActionPreference is "Stop" turns any message on it
    # into a fatal error, so the preference is relaxed for this call only.
    param([scriptblock]$Command)
    $ErrorActionPreference = "Continue"
    & $Command 2>$null
}

# 1. cluster
$clusters = Invoke-Quiet { kind get clusters }
if ($clusters -notcontains $Cluster) {
    Write-Host "Creating kind cluster '$Cluster' (first time takes a minute or two)"
    Invoke-Checked { kind create cluster --config infra/kind/cluster.yaml } "kind create cluster"
}
Invoke-Checked { kubectl config use-context "kind-$Cluster" | Out-Null } "kubectl context"

# 2. images: tag with the commit, so a rebuild always rolls out new pods
$tag = (git rev-parse --short HEAD).Trim()
if (git status --porcelain) { $tag = "$tag-dirty-" + (Get-Date -Format "HHmmss") }
if ($SkipBuild) {
    $tag = (kubectl get deploy "$Release-win-prob-api" -n $Namespace -o jsonpath="{.spec.template.spec.containers[0].image}").Split(":")[-1]
    Write-Host "Reusing images tagged $tag"
} else {
    foreach ($img in @(@{Name = "live-win-prob/api"; File = "Dockerfile"},
                       @{Name = "live-win-prob/stream"; File = "Dockerfile.stream"})) {
        Write-Host "`nBuilding $($img.Name):$tag"
        Invoke-Checked { docker build -q -f $img.File -t "$($img.Name):$tag" . } "docker build $($img.File)"
        Write-Host "Loading into kind"
        Invoke-Checked { kind load docker-image "$($img.Name):$tag" --name $Cluster } "kind load $($img.Name)"
    }
}

# 3. namespace and AWS credentials secret (no pipes: Windows PowerShell can
#    alter text passed between programs, see scripts/push_images.ps1)
Invoke-Quiet { kubectl get namespace $Namespace } | Out-Null
if ($LASTEXITCODE -ne 0) { Invoke-Checked { kubectl create namespace $Namespace } "create namespace" }

$bucket = terraform "-chdir=infra/terraform" output -raw bucket
if ($LASTEXITCODE -ne 0 -or -not $bucket) { throw "terraform output 'bucket' missing: run terraform apply first" }

$creds = aws configure export-credentials --format env-no-export
if ($LASTEXITCODE -ne 0) { throw "could not read AWS CLI credentials (aws configure export-credentials)" }
$envFile = New-TemporaryFile
try {
    # keys go through a temporary file, never on a command line or the screen
    Set-Content -Path $envFile -Value $creds -Encoding ascii
    kubectl delete secret aws-credentials -n $Namespace --ignore-not-found | Out-Null
    Invoke-Checked { kubectl create secret generic aws-credentials -n $Namespace "--from-env-file=$envFile" | Out-Null } "create secret"
} finally {
    Remove-Item $envFile -Force
}

# 4. helm release
$helmArgs = @(
    "upgrade", "--install", $Release, $Chart,
    "--namespace", $Namespace,
    "-f", "$Chart/values-kind.yaml",
    "--set", "image.api.tag=$tag",
    "--set", "image.stream.tag=$tag",
    "--set", "replay.dataUri=s3://$bucket/data",
    "--wait", "--timeout", "5m"
)
if (-not $BakedModel) { $helmArgs += @("--set", "api.modelPath=s3://$bucket/models/logreg/champion.json") }
Write-Host "`nInstalling Helm release '$Release' (waits until all pods are ready)"
Invoke-Checked { helm @helmArgs } "helm upgrade --install"

kubectl get pods -n $Namespace
Write-Host "`nAPI:          http://localhost:8080/docs"
Write-Host "Live ticker:  kubectl logs -n $Namespace -f deploy/$Release-win-prob-predictor"
Write-Host "Replay:       .\scripts\k8s_replay.ps1"
