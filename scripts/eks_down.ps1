<#
Remove the app and destroy the EKS cluster, its nodes, network and IAM roles.
The S3 bucket, ECR images and MLflow history are in other stacks and stay.

  .\scripts\eks_down.ps1     # asks for "yes" before destroying
#>
$ErrorActionPreference = "Stop"

function Invoke-Quiet {
    # Run a command whose error output is expected (e.g. "not found"). In
    # Windows PowerShell, redirecting a program's error output while
    # $ErrorActionPreference is "Stop" makes any message on it fatal, so the
    # preference is relaxed for this call only.
    param([scriptblock]$Command)
    $ErrorActionPreference = "Continue"
    & $Command 2>$null
}

# Uninstall first, so nothing created from inside Kubernetes is left behind
# in the VPC (it would block the network from being deleted).
Invoke-Quiet { helm uninstall winprob -n winprob }
if ($LASTEXITCODE -ne 0) { Write-Host "(no Helm release found, continuing)" }

terraform "-chdir=infra/eks" destroy
if ($LASTEXITCODE -ne 0) { throw "terraform destroy failed: run it again, or check the AWS console" }

Write-Host "`nEKS stack destroyed. Tomorrow, check Billing -> Bills: EKS and EC2 charges should stop at today's date."
