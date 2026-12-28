# --------------------------------------------------------------------------
# IAM roles for the cluster and the nodes
# --------------------------------------------------------------------------

data "aws_iam_policy_document" "eks_assume" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "Service"
      identifiers = ["eks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "cluster" {
  name               = "${var.cluster_name}-cluster"
  assume_role_policy = data.aws_iam_policy_document.eks_assume.json
}

resource "aws_iam_role_policy_attachment" "cluster" {
  role       = aws_iam_role.cluster.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy"
}

data "aws_iam_policy_document" "node_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "node" {
  name               = "${var.cluster_name}-node"
  assume_role_policy = data.aws_iam_policy_document.node_assume.json
}

resource "aws_iam_role_policy_attachment" "node" {
  for_each = toset([
    "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy",
    "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly", # pull images from ECR
  ])
  role       = aws_iam_role.node.name
  policy_arn = each.value
}

# --------------------------------------------------------------------------
# Cluster and nodes
# --------------------------------------------------------------------------

resource "aws_eks_cluster" "this" {
  name     = var.cluster_name
  role_arn = aws_iam_role.cluster.arn
  # version left out: EKS uses its current default Kubernetes version

  vpc_config {
    subnet_ids              = aws_subnet.public[*].id
    endpoint_public_access  = true
    endpoint_private_access = true
    public_access_cidrs     = var.admin_cidrs # only your IP can reach the API
  }

  access_config {
    authentication_mode                         = "API"
    bootstrap_cluster_creator_admin_permissions = true # whoever runs terraform gets kubectl admin
  }

  depends_on = [aws_iam_role_policy_attachment.cluster]
}

resource "aws_eks_node_group" "default" {
  cluster_name    = aws_eks_cluster.this.name
  node_group_name = "default"
  node_role_arn   = aws_iam_role.node.arn
  subnet_ids      = aws_subnet.public[*].id

  capacity_type  = "SPOT" # about 70% cheaper; fine for a demo that can tolerate a node being replaced
  instance_types = var.node_instance_types

  scaling_config {
    desired_size = var.node_count
    min_size     = var.node_count
    max_size     = var.node_count + 1
  }

  update_config {
    max_unavailable = 1
  }

  depends_on = [aws_iam_role_policy_attachment.node]
}

# Lets pods receive IAM credentials (EKS Pod Identity), see app_access below.
resource "aws_eks_addon" "pod_identity" {
  cluster_name = aws_eks_cluster.this.name
  addon_name   = "eks-pod-identity-agent"
  depends_on   = [aws_eks_node_group.default]
}

# --------------------------------------------------------------------------
# App access to S3: read-only, two prefixes, no keys anywhere
# --------------------------------------------------------------------------

data "aws_caller_identity" "current" {}

locals {
  # same name as in infra/terraform
  bucket     = "${var.project}-${data.aws_caller_identity.current.account_id}-${var.region}"
  bucket_arn = "arn:aws:s3:::${local.bucket}"
}

data "aws_iam_policy_document" "pods_assume" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "Service"
      identifiers = ["pods.eks.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "app_s3_read" {
  statement {
    sid       = "ReadModelsAndData"
    actions   = ["s3:GetObject"]
    resources = ["${local.bucket_arn}/models/*", "${local.bucket_arn}/data/*"]
  }
  statement {
    # lets S3 answer "not found" instead of "access denied" for missing files
    sid       = "ListThosePrefixes"
    actions   = ["s3:ListBucket"]
    resources = [local.bucket_arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["models/*", "data/*"]
    }
  }
}

resource "aws_iam_role" "app" {
  name               = "${var.cluster_name}-app"
  assume_role_policy = data.aws_iam_policy_document.pods_assume.json
}

resource "aws_iam_role_policy" "app_s3_read" {
  name   = "s3-read-models-and-data"
  role   = aws_iam_role.app.id
  policy = data.aws_iam_policy_document.app_s3_read.json
}

# Pods using this namespace + service account get the role's credentials.
resource "aws_eks_pod_identity_association" "app" {
  cluster_name    = aws_eks_cluster.this.name
  namespace       = var.app_namespace
  service_account = var.app_service_account
  role_arn        = aws_iam_role.app.arn
  depends_on      = [aws_eks_addon.pod_identity]
}
