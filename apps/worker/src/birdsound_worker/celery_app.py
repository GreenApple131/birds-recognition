"""Celery CLI entry point for the worker and beat containers:

- worker: ``celery -A birdsound_worker.celery_app worker``
- beat:   ``celery -A birdsound_worker.celery_app beat``

Importing this module loads the settings: a missing variable stops the process here.
Code that only needs the app's shape (tests) uses ``app_factory.create_celery_app``.
"""

from birdsound_common.settings import load_settings
from birdsound_worker.app_factory import create_celery_app
from birdsound_worker.settings import WorkerSettings

app = create_celery_app(load_settings(WorkerSettings))
