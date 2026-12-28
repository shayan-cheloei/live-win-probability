output "cluster_name" {
  value = aws_eks_cluster.this.name
}

output "region" {
  value = var.region
}

output "app_role_arn" {
  description = "IAM role the pods use for S3 (read-only: models/ and data/)."
  value       = aws_iam_role.app.arn
}

output "kubeconfig_command" {
  value = "aws eks update-kubeconfig --name ${aws_eks_cluster.this.name} --region ${var.region}"
}
