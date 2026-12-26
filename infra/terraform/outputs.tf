output "region" {
  value = var.region
}

output "account_id" {
  value = local.account_id
}

output "bucket" {
  description = "S3 bucket for data, models and reports."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ecr_api_url" {
  description = "Push the API image here."
  value       = aws_ecr_repository.this["api"].repository_url
}

output "ecr_stream_url" {
  description = "Push the streaming image here."
  value       = aws_ecr_repository.this["stream"].repository_url
}

output "ecr_registry" {
  description = "Registry host for docker login."
  value       = split("/", aws_ecr_repository.this["api"].repository_url)[0]
}
