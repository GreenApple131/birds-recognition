"""Database dumps in the object storage (P8-T6); used by infra/backup/*.sh.

    python -m birdsound_db.backup put < file.dump      # store it, print the key
    python -m birdsound_db.backup get [key] > file     # the newest one without a key

Only the transport: pg_dump and pg_restore run in the postgres container, because their version
has to match the server. Old dumps are deleted by a lifecycle rule of the bucket, so the machine
that makes backups needs no right to delete them.
"""

import argparse
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from birdsound_common.settings import S3Settings, load_settings
from birdsound_common.storage import ObjectStorage

PREFIX = "postgres/"


class BackupSettings(S3Settings):
    s3_bucket_backups: str


def key_for(moment: datetime) -> str:
    """Sorted by name is sorted by time."""
    return f"{PREFIX}{moment.astimezone(UTC):%Y-%m-%dT%H%M%SZ}.dump"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Store and fetch database dumps")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("put", help="store the dump from stdin")
    commands.add_parser("get", help="write a dump to stdout").add_argument("key", nargs="?")
    args = parser.parse_args(argv)
    settings = load_settings(BackupSettings)
    storage = ObjectStorage(settings, settings.s3_bucket_backups)

    with tempfile.TemporaryDirectory(prefix="backup-") as folder:
        path = Path(folder) / "database.dump"
        if args.command == "put":
            with path.open("wb") as file:
                shutil.copyfileobj(sys.stdin.buffer, file)
            if path.stat().st_size == 0:
                print("nothing on stdin: no backup stored", file=sys.stderr)
                return 1
            key = key_for(datetime.now(UTC))
            storage.put_file(key, path)
            print(key)
            return 0
        key = args.key
        if key is None:
            newest = storage.newest(PREFIX)
            if newest is None:
                print("there are no backups yet", file=sys.stderr)
                return 1
            key = newest.key
        storage.get_file(key, path)
        print(key, file=sys.stderr)
        with path.open("rb") as file:
            shutil.copyfileobj(file, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
