"""Once an hour: when was the last backup? The answer goes to Prometheus, which raises the alarm.

The script that makes backups cannot report that it did not run.
"""

import logging

from birdsound_common.storage import ObjectStorage
from birdsound_db.backup import PREFIX
from birdsound_worker.metrics import LAST_BACKUP
from birdsound_worker.runtime import Runtime

logger = logging.getLogger(__name__)


def watch_backups(runtime: Runtime) -> None:
    bucket = runtime.settings.s3_bucket_backups
    if bucket is None:  # backups are made on the server only
        return
    newest = ObjectStorage(runtime.settings, bucket).newest(PREFIX)
    if newest is None:
        logger.warning("there are no backups yet")
        return
    LAST_BACKUP.set(newest.modified.timestamp())
