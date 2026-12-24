"""What a worker does with the default model before it takes tasks."""

import logging

from birdsound_db.analyses import find_model
from birdsound_worker.analysis import TRANSIENT
from birdsound_worker.metrics import MODEL_INFO
from birdsound_worker.model_store import ModelMismatchError
from birdsound_worker.runtime import runtime

logger = logging.getLogger(__name__)


def check_default_model() -> None:
    """Runs in the parent process, before it forks: files only, nothing is loaded.

    Exits the process on a mismatch. ``SystemExit`` and not an ordinary exception: Celery
    logs those from signal handlers and starts anyway.
    """
    try:
        with runtime().sessions() as db:
            model = find_model(db)
        if model is None:
            logger.warning("no default model yet: register one (birdsound_ml.export.register)")
            return
        runtime().models.fetch(model)
        logger.info("default model %s is in order", model.version)
    except ModelMismatchError as error:
        raise SystemExit(f"refusing to start: {error}") from error
    except TRANSIENT as error:  # the tasks have retries for this
        logger.warning("default model not checked: %s", error)
    finally:
        # connections must not survive into the forked children
        runtime().close()


def load_default_model() -> None:
    """Runs in every child process. Any problem shows up again, and is handled, in a task."""
    import torch  # spectrograms are computed by torch, with a thread pool of its own

    torch.set_num_threads(runtime().settings.ort_intra_op_threads)
    try:
        with runtime().sessions() as db:
            model = find_model(db)
        if model is not None:
            runtime().models.analyzer(model)
            MODEL_INFO.labels(model.version, model.config_hash).set(1)
    except Exception:
        logger.exception("default model not loaded")
