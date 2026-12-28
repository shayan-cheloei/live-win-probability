terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.70, < 7.0"
    }
  }
  # Separate stack and state from infra/terraform (S3 + ECR), so destroying
  # the cluster never touches the data, models or images.
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project   = var.project
      Stack     = "eks"
      ManagedBy = "terraform"
      Repo      = "github.com/shayan-cheloei/live-win-probability"
    }
  }
}
