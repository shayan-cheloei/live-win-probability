variable "region" {
  type    = string
  default = "eu-central-1"
}

variable "project" {
  type    = string
  default = "live-win-prob"
}

variable "cluster_name" {
  type    = string
  default = "winprob"
}

variable "admin_cidrs" {
  description = "IP ranges allowed to reach the Kubernetes API endpoint. scripts/eks_up.ps1 sets this to your current public IP."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "node_instance_types" {
  description = "Spot instance types for the nodes; several types make spot capacity easier to get."
  type        = list(string)
  default     = ["t3.medium", "t3a.medium"]
}

variable "node_count" {
  type    = number
  default = 2
}

variable "app_namespace" {
  type    = string
  default = "winprob"
}

variable "app_service_account" {
  description = "Service account used by the Helm release (<release>-<chart>)."
  type        = string
  default     = "winprob-win-prob"
}
