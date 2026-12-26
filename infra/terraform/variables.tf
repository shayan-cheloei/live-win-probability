variable "region" {
  description = "AWS region for all resources."
  type        = string
  default     = "eu-central-1" # Frankfurt, the closest region to Slovenia
}

variable "project" {
  description = "Short name used in resource names and tags."
  type        = string
  default     = "live-win-prob"
}

variable "image_retention_count" {
  description = "How many images to keep per ECR repository; older ones are deleted automatically."
  type        = number
  default     = 10
}
