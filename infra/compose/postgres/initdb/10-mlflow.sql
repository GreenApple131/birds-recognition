-- MLflow backend store lives in the same Postgres, in its own database (compose profile `ml`).
-- Scripts in /docker-entrypoint-initdb.d run ONLY when the data volume is empty (first start).
CREATE DATABASE mlflow;
