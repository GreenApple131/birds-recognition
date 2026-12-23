"""Configuration of the offline pipeline (fields and sources: birdsound_common.settings)."""

from pydantic import HttpUrl, SecretStr

from birdsound_common.settings import ServiceSettings


class XenoCantoSettings(ServiceSettings):
    """xeno-canto API v3. The key is personal: it lives in .env only, never in code or git."""

    xc_api_key: SecretStr
    # Required by xeno-canto since November 2026 (bot protection blocks requests without it).
    # Generic by default; add a contact if you like, e.g. "birdsound-id/0.1 (you@example.com)".
    xc_user_agent: str = "birdsound-id/0.1"


class TrackingSettings(ServiceSettings):
    """The MLflow server that keeps the training runs (compose profile ``ml``)."""

    mlflow_tracking_uri: HttpUrl = HttpUrl("http://localhost:5001")
