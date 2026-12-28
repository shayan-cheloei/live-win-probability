<#
Create the EKS cluster and deploy the app to it. Costs money while it runs
(about 3-4 USD/day): run .\scripts\eks_down.ps1 the same day.

Usage, from the project root:
  .\scripts\eks_up.ps1              # terraform apply (asks for "yes"), then deploy
  .\scripts\eks_up.ps1 -SkipInfra   # cluster already up: only redeploy the app

Needs: the infra/terraform stack applied (S3 + ECR), images for the current
commit pushed with .\scripts\push_images.ps1, and the champion promoted.
#>
param([switch]$SkipInfra)

$ErrorActionPreference = "Stop"
$Namespace = "winprob"
$Release   = "winprob"
$Chart     = "deploy/helm/win-prob"

function Invoke-Checked {
    param([scriptblock]$Command, [string]$What)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

function Invoke-Quiet {
    # Run a command whose error output is expected (e.g. "not found"). In
    # Windows PowerShell, redirecting a program's error output while
    # $ErrorActionPreference is "Stop" makes any message on it fatal, so the
    # preference is relaxed for this call only.
    param([scriptblock]$Command)
    $ErrorActionPreference = "Continue"
    & $Command 2>$null
}

function Get-TfOutput([string]$Dir, [string]$Name) {
    $value = terraform "-chdir=$Dir" output -raw $Name
    if ($LASTEXITCODE -ne 0 -or -not $value) { throw "terraform output '$Name' missing in $Dir" }
    return $value
}

# 1. the images for this commit must already be in ECR
if (git status --porcelain) { throw "uncommitted changes: commit and run .\scripts\push_images.ps1 first" }
$tag = (git rev-parse --short HEAD).Trim()
$apiRepo = Get-TfOutput "infra/terraform" "ecr_api_url"
$strRepo = Get-TfOutput "infra/terraform" "ecr_stream_url"
$bucket  = Get-TfOutput "infra/terraform" "bucket"
$region  = Get-TfOutput "infra/terraform" "region"
foreach ($repo in @($apiRepo, $strRepo)) {
    $name = $repo.Split("/", 2)[1]
    aws ecr describe-images --region $region --repository-name $name --image-ids "imageTag=$tag" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "image ${name}:$tag not in ECR: run .\scripts\push_images.ps1 first" }
}
Write-Host "Images for commit $tag found in ECR"

# 2. cluster (only your current IP may reach its API endpoint)
if (-not $SkipInfra) {
    $myIp = (Invoke-RestMethod -Uri "https://checkip.amazonaws.com").Trim()
    Write-Host "Restricting the cluster API endpoint to $myIp/32"
    # a .auto.tfvars.json file is read by terraform automatically (and git-ignored)
    @{ admin_cidrs = @("$myIp/32") } | ConvertTo-Json | Set-Content -Path "infra/eks/admin.auto.tfvars.json" -Encoding ascii

    Invoke-Checked { terraform "-chdir=infra/eks" init -input=false } "terraform init"
    Write-Host "`nCreating the cluster takes about 15 minutes. Review the plan and type 'yes'."
    Invoke-Checked { terraform "-chdir=infra/eks" apply } "terraform apply"
}

$cluster = Get-TfOutput "infra/eks" "cluster_name"
Invoke-Checked { aws eks update-kubeconfig --name $cluster --region $region } "update kubeconfig"
Invoke-Checked { kubectl get nodes } "kubectl get nodes"

# 3. app (the namespace must match the pod identity association in infra/eks)
$ns = Invoke-Quiet { kubectl get namespace $Namespace -o name }
if (-not $ns) { Invoke-Checked { kubectl create namespace $Namespace } "create namespace" }

Write-Host "`nInstalling Helm release '$Release' on EKS"
Invoke-Checked {
    helm upgrade --install $Release $Chart --namespace $Namespace `
        -f "$Chart/values-eks.yaml" `
        --set "image.api.repository=$apiRepo" --set "image.api.tag=$tag" `
        --set "image.stream.repository=$strRepo" --set "image.stream.tag=$tag" `
        --set "api.modelPath=s3://$bucket/models/logreg/champion.json" `
        --set "replay.dataUri=s3://$bucket/data" `
        --wait --timeout 10m
} "helm upgrade --install"

kubectl get pods -n $Namespace -o wide
Write-Host "`nAPI:         kubectl port-forward -n $Namespace svc/$Release-win-prob-api 8000:8000   then http://localhost:8000/docs"
Write-Host "Live ticker: kubectl logs -n $Namespace -f deploy/$Release-win-prob-predictor"
Write-Host "Replay:      .\scripts\k8s_replay.ps1 -ValuesFile values-eks.yaml"
Write-Host "`nWhen done:   .\scripts\eks_down.ps1   (the cluster costs money while it runs)"
