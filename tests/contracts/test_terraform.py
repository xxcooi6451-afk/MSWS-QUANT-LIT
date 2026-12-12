"""Contract: Terraform must define cloud infrastructure as code."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TF = ROOT / "terraform"


def test_terraform_files_exist():
    for name in ("main.tf", "variables.tf", "s3.tf", "iam.tf", "outputs.tf"):
        assert (TF / name).exists(), f"missing terraform file: {name}"


def test_backup_bucket_has_lifecycle():
    text = (TF / "s3.tf").read_text(encoding="utf-8")
    assert "aws_s3_bucket" in text
    assert "lifecycle" in text.lower()
    assert "expiration" in text.lower()
    assert "backup_retention_days" in text


def test_backup_bucket_is_encrypted():
    text = (TF / "s3.tf").read_text(encoding="utf-8")
    assert "server_side_encryption" in text
    assert "AES256" in text


def test_backup_bucket_blocks_public_access():
    text = (TF / "s3.tf").read_text(encoding="utf-8")
    assert "public_access_block" in text
    assert "block_public_acls" in text


def test_iam_policy_is_least_privilege():
    text = (TF / "iam.tf").read_text(encoding="utf-8")
    assert "PutObject" in text
    assert "GetObject" in text
    # Should NOT have destructive permissions
    assert "DeleteBucket" not in text
    assert "*:*" not in text


def test_outputs_are_exported():
    text = (TF / "outputs.tf").read_text(encoding="utf-8")
    assert "backup_bucket_name" in text
    assert "backup_bucket_arn" in text
    assert "backup_writer_policy_arn" in text
