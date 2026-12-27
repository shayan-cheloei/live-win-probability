<#
Delete the local kind cluster and everything in it (AWS resources are not touched).
  .\scripts\k8s_down.ps1
#>
kind delete cluster --name winprob
