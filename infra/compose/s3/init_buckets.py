"""Create the local S3 buckets (idempotent). Compose one-shot service `s3-init`.

Runs in the api image (it has boto3). On AWS the buckets come from infrastructure
setup instead, see docs/06-data-model.md#object-storage.
"""

import os

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

# bucket -> versioning (model artifacts must never be silently overwritten)
BUCKETS = {
    os.environ["S3_BUCKET_MEDIA"]: False,
    os.environ["S3_BUCKET_MODELS"]: True,
    os.environ["S3_BUCKET_MLFLOW"]: False,
}


def main() -> None:
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name="us-east-1",
        # bucket in the path (http://s3:9000/bucket), not in the hostname (bucket.s3:9000)
        config=Config(s3={"addressing_style": "path"}),
    )
    for bucket, versioned in BUCKETS.items():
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
