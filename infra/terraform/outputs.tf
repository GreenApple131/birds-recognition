output "address" {
  description = "Point the A record of the domain here"
  value       = aws_eip.server.public_ip
}

output "buckets" {
  description = "S3_BUCKET_* for the .env of the server"
  value       = { for name, bucket in aws_s3_bucket.this : name => bucket.id }
}
