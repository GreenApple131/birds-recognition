variable "region" {
  type    = string
  default = "eu-central-1" # Frankfurt: the closest big region to Ukraine
}

variable "instance_type" {
  type    = string
  default = "t3.large" # 2 vCPU, 8 GB
}

variable "ssh_public_key" {
  description = "Contents of ~/.ssh/<key>.pub"
  type        = string
}

variable "ssh_from" {
  description = "Addresses that may use SSH, e.g. [\"203.0.113.7/32\"]"
  type        = list(string)

  validation {
    condition     = !contains(var.ssh_from, "0.0.0.0/0")
    error_message = "SSH must not be open to the whole internet."
  }
}

variable "monthly_budget_usd" {
  type = string
}

variable "alert_email" {
  description = "Who gets the letters about the budget"
  type        = string
}
