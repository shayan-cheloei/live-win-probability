terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.70, < 7.0"
    }
  }

  # State is kept locally in this folder (git-ignored). For a team you would
  # move it to an S3 backend with state locking; for a one-person portfolio
  # project local state keeps the setup simple.
}

provider "aws" {
  region = var.region

  # Every resource gets these tags, so the project's costs are easy to find
  # in Cost Explorer and nothing is left behind unnoticed.
  default_tags {
    tags = {
      Project   = var.project
      ManagedBy = "terraform"
      Repo      = "github.com/shayan-cheloei/live-win-probability"
    }
  }
}
