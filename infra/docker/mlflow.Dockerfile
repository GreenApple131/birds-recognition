# MLflow tracking server (compose profile `ml`). The official image ships MLflow only:
# it needs a Postgres driver for the backend store and boto3 for S3 artifacts.
# psycopg 3, not psycopg2: SQLAlchemy 2.1 (inside this image) maps postgresql:// to psycopg 3.
FROM ghcr.io/mlflow/mlflow:v3.18.2

RUN pip install --no-cache-dir "psycopg[binary]==3.3.10" boto3==1.45.5
