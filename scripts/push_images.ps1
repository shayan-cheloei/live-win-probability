<#
Build both container images and push them to ECR, tagged with the git commit.

Usage (from the project root, after "terraform apply"):
  .\scripts\push_images.ps1
  .\scripts\push_images.ps1 -AllowDirty   # push even with uncommitted changes

The tag is the short commit hash, so every image in ECR points to the exact
code it was built from. That is why uncommitted changes stop the script: the
image would contain code that is not in that commit.
#>
param([switch]$AllowDirty)

$ErrorActionPreference = "Stop"

function Invoke-Checked {
    # PowerShell does not stop on a failing external command by itself.
    param([scriptblock]$Command, [string]$What)
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

function Get-TfOutput([string]$Name) {
    $value = terraform "-chdir=infra/terraform" output -raw $Name
    if ($LASTEXITCODE -ne 0 -or -not $value) { throw "terraform output '$Name' missing: run terraform apply first" }
    return $value
}

if (-not (Test-Path "models/logreg_params.json")) {
    throw "models/logreg_params.json not found: run python src/models/export_logreg.py first"
}
if (-not $AllowDirty -and (git status --porcelain)) {
    throw "uncommitted changes: commit first so the image tag matches the code (or use -AllowDirty)"
}

$tag      = (git rev-parse --short HEAD).Trim()
$region   = Get-TfOutput "region"
$registry = Get-TfOutput "ecr_registry"
$apiRepo  = Get-TfOutput "ecr_api_url"
$strRepo  = Get-TfOutput "ecr_stream_url"

Write-Host "Logging in to $registry"
# Windows PowerShell's pipe can re-encode text (e.g. add a byte-order mark),
# which ECR rejects with "400 Bad Request". cmd's pipe passes the token unchanged.
Invoke-Checked { cmd /c "aws ecr get-login-password --region $region | docker login --username AWS --password-stdin $registry" } "docker login"

$images = @(
    @{ Repo = $apiRepo; Dockerfile = "Dockerfile" },
    @{ Repo = $strRepo; Dockerfile = "Dockerfile.stream" }
)
foreach ($img in $images) {
    $ref = "$($img.Repo):$tag"
    Write-Host "`nBuilding $ref"
    Invoke-Checked { docker build -f $img.Dockerfile -t $ref . } "docker build $($img.Dockerfile)"
    Write-Host "Pushing $ref"
    Invoke-Checked { docker push $ref } "docker push $ref"
}

Write-Host "`nDone. Images tagged $tag :"
Write-Host "  $apiRepo`:$tag"
Write-Host "  $strRepo`:$tag"
