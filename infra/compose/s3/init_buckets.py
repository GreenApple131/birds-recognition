"""Create the local S3 buckets (idempotent). Compose one-shot service `s3-init`.

Runs in the api image (it has boto3 and birdsound_common). On AWS the buckets come from infrastructure
setup instead, see docs/06-data-model.md#object-storage.
"""

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from birdsound_common.settings import S3Settings, load_settings


class InitSettings(S3Settings):
    s3_bucket_mlflow: str  # only this script and the mlflow service know this bucket


def main() -> None:
    settings = load_settings(InitSettings)
    secret_key = settings.s3_secret_key.get_secret_value() if settings.s3_secret_key else None
    s3 = boto3.client(
        "s3",
        endpoint_url=str(settings.s3_endpoint) if settings.s3_endpoint else None,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=secret_key,
        region_name=settings.s3_region,
        # bucket in the path (http://s3:9000/bucket), not in the hostname (bucket.s3:9000)
        config=Config(s3={"addressing_style": "path"}),
    )
    # bucket -> versioning (model artifacts must never be silently overwritten)
    buckets = {
        settings.s3_bucket_media: False,
        settings.s3_bucket_models: True,
        settings.s3_bucket_mlflow: False,
    }
    for bucket, versioned in buckets.items():
        # HeadBucket, not "create and catch": in us-east-1 S3 answers 200 to CreateBucket
        # for a bucket you already own, so the error never comes.
        try:
            s3.head_bucket(Bucket=bucket)
            print(f"bucket {bucket} exists")
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
                raise
            s3.create_bucket(Bucket=bucket)
            print(f"created bucket {bucket}")
        if versioned:
            s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
            print(f"versioning enabled on {bucket}")


if __name__ == "__main__":
    main()
