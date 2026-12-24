"""Model packages: object storage → local disk → memory.

A model that does not match its registration would give wrong birds without any error, so the
checksum of the file and the hash of the preprocessing are compared with the database.
"""

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from audio_core.model_package import CONFIG_FILE, MODEL_FILE, ModelConfig, load_model_config
from birdsound_common.storage import ObjectStorage
from birdsound_db.models import ModelVersion

if TYPE_CHECKING:
    from audio_core.pipeline import Analyzer


class ModelMismatchError(Exception):
    """The package and its registration contradict each other; a retry will not help."""


class ModelStore:
    def __init__(self, storage: ObjectStorage, cache_dir: Path, *, threads: int) -> None:
        self._storage = storage
        self._cache_dir = cache_dir
        self._threads = threads
        self._loaded: dict[str, Analyzer] = {}

    def analyzer(self, model: ModelVersion) -> "Analyzer":
        """Loading takes longer than most analyses, so a process does it once per version."""
        if model.version not in self._loaded:
            from audio_core.pipeline import Analyzer  # torch and onnxruntime: only when needed

            directory = self.fetch(model)
            self._loaded[model.version] = Analyzer(directory, threads=self._threads)
        return self._loaded[model.version]

    def fetch(self, model: ModelVersion) -> Path:
        """Directory with the checked package, downloaded unless it is there already."""
        # the checksum in the name: a version registered again gets a directory of its own
        directory = self._cache_dir / f"{model.version}-{model.onnx_sha256[:12]}"
        if not directory.exists():
            self._download(model, directory)
        self.check(model, directory)
        return directory

    def check(self, model: ModelVersion, directory: Path) -> ModelConfig:
        try:
            config = load_model_config(directory / CONFIG_FILE)
        except ValidationError as error:
            raise ModelMismatchError(f"{model.version}: {error}") from error
        if config.config_hash != model.config_hash:
            raise ModelMismatchError(
                f"{model.version}: preprocessing {config.config_hash[:16]} in the package, "
                f"{model.config_hash[:16]} in the database"
            )
        if config.labels != model.labels:
            raise ModelMismatchError(f"{model.version}: the labels differ from the database")
        return config

    def _download(self, model: ModelVersion, directory: Path) -> None:
        """Into a temporary directory first: a process killed halfway leaves nothing usable."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        partial = Path(tempfile.mkdtemp(prefix="partial-", dir=self._cache_dir))
        try:
            folder = model.onnx_key.rsplit("/", 1)[0]
            self._storage.get_file(model.onnx_key, partial / MODEL_FILE)
            self._storage.get_file(f"{folder}/{CONFIG_FILE}", partial / CONFIG_FILE)
            with (partial / MODEL_FILE).open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest != model.onnx_sha256:
                raise ModelMismatchError(f"{model.version}: checksum of {MODEL_FILE} is wrong")
            try:
                partial.rename(directory)
            except OSError:
                if not directory.exists():  # else: another process was faster, same content
                    raise
        finally:
            shutil.rmtree(partial, ignore_errors=True)
