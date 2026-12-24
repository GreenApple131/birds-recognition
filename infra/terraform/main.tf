# The server of the demo (ADR-0008): one EC2 instance, three private buckets, a budget alarm.
# How to use it: docs/10-ops-and-deploy.md#деплой-на-aws

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = "birdsound" }
  }
}

data "aws_caller_identity" "me" {}

data "aws_vpc" "default" {
  default = true
}

# --- Buckets ---

locals {
  # bucket names are global: the account id keeps ours unique
  suffix = data.aws_caller_identity.me.account_id
  buckets = {
    media   = { versioned = false }
    models  = { versioned = true }
    backups = { versioned = true }
  }
}

resource "aws_s3_bucket" "this" {
  for_each = local.buckets
  bucket   = "birdsound-${each.key}-${local.suffix}"
}

resource "aws_s3_bucket_public_access_block" "this" {
  for_each                = aws_s3_bucket.this
  bucket                  = each.value.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "this" {
  for_each = { for name, options in local.buckets : name => options if options.versioned }
  bucket   = aws_s3_bucket.this[each.key].id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "media" {
  bucket = aws_s3_bucket.this["media"].id
  rule {
    id     = "unfinished-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "backups" {
  depends_on = [aws_s3_bucket_versioning.this]
  bucket     = aws_s3_bucket.this["backups"].id
  rule {
    id     = "two-weeks"
    status = "Enabled"
    filter {}
    expiration {
      days = 14
    }
    # an overwritten or expired dump becomes an old version, which stays for two weeks more: the
    # server may overwrite a dump, and there must be time to notice it
    noncurrent_version_expiration {
      noncurrent_days = 14
    }
  }
}

# --- What the server may do: no keys on it, only this role ---

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "server" {
  statement {
    sid       = "List"
    actions   = ["s3:ListBucket"]
    resources = [for bucket in aws_s3_bucket.this : bucket.arn]
  }
  statement {
    sid       = "Media"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.this["media"].arn}/*"]
  }
  statement {
    sid       = "Models"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.this["models"].arn}/*"]
  }
  # no DeleteObject: whoever breaks into the server cannot destroy the backups
  statement {
    sid       = "Backups"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.this["backups"].arn}/*"]
  }
}

resource "aws_iam_role" "server" {
  name               = "birdsound-server"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy" "server" {
  name   = "buckets"
  role   = aws_iam_role.server.id
  policy = data.aws_iam_policy_document.server.json
}

resource "aws_iam_instance_profile" "server" {
  name = "birdsound-server"
  role = aws_iam_role.server.name
}

# --- The server ---

data "aws_ssm_parameter" "ubuntu" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

resource "aws_key_pair" "admin" {
  key_name   = "birdsound-admin"
  public_key = var.ssh_public_key
}

resource "aws_security_group" "server" {
  name        = "birdsound-server"
  description = "HTTPS for everybody, SSH for the administrator"
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_vpc_security_group_ingress_rule" "web" {
  for_each          = { http = ["tcp", 80], https = ["tcp", 443], http3 = ["udp", 443] }
  security_group_id = aws_security_group.server.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = each.value[0]
  from_port         = each.value[1]
  to_port           = each.value[1]
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  for_each          = toset(var.ssh_from)
  security_group_id = aws_security_group.server.id
  cidr_ipv4         = each.value
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.server.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

resource "aws_instance" "server" {
  ami                    = data.aws_ssm_parameter.ubuntu.insecure_value
  instance_type          = var.instance_type
  key_name               = aws_key_pair.admin.key_name
  iam_instance_profile   = aws_iam_instance_profile.server.name
  vpc_security_group_ids = [aws_security_group.server.id]
  user_data              = file("${path.module}/setup.sh")

  metadata_options {
    http_tokens = "required" # IMDSv2 only
    # a container is one network hop further away than the instance itself
    http_put_response_hop_limit = 2
  }

  # T3 pays extra when the CPU credits run out; "standard" slows down instead
  credit_specification {
    cpu_credits = "standard"
  }

  root_block_device {
    volume_type = "gp3"
    volume_size = 30
    encrypted   = true
  }

  tags = { Name = "birdsound" }

  lifecycle {
    # a newer Ubuntu image must not replace a server that holds the database
    ignore_changes  = [ami, user_data]
    prevent_destroy = true
  }
}

resource "aws_eip" "server" {
  instance = aws_instance.server.id
}

# --- Money ---

resource "aws_budgets_budget" "monthly" {
  name         = "birdsound"
  budget_type  = "COST"
  time_unit    = "MONTHLY"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"

  dynamic "notification" {
    for_each = { half = ["ACTUAL", 50], all = ["ACTUAL", 100], soon = ["FORECASTED", 100] }
    content {
      comparison_operator        = "GREATER_THAN"
      notification_type          = notification.value[0]
      threshold                  = notification.value[1]
      threshold_type             = "PERCENTAGE"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}
