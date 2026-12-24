"""Is the exported model the same model, and how fast is it? (P5-T2, P5-T4)

    uv run python -m birdsound_ml.export.verify ml/runs/<id>

Compares PyTorch with ONNX Runtime on real windows of the validation split, then measures
fp32 and int8 variants. Nothing else should run meanwhile: the times are for an idle machine.
"""

import argparse
import logging
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from audio_core.model_package import MODEL_FILE
from birdsound_ml.data.feature_cache import open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.evaluation.metrics import (
    macro_average_precision,
    per_class_scores,
    pick_thresholds,
)
from birdsound_ml.export.to_onnx import export_package
from birdsound_ml.paths import REPORTS_DIR
from birdsound_ml.training.checkpoint import Checkpoint, load_checkpoint
from birdsound_ml.training.config import load_train_config
from birdsound_ml.training.dataset import CachedWindowDataset

type Array = npt.NDArray[np.floating]
type Predict = Callable[[npt.NDArray[np.float32]], Array]  # features → logits

PARITY_WINDOWS = 200
CALIBRATION_WINDOWS = 128
MINUTE = 23  # windows of 5 s with a step of 2.5 s in one minute
MAX_DIFFERENCE = 1e-4
MAX_F1_LOSS, MIN_SPEEDUP = 0.01, 1.3  # when int8 is worth it (docs/04-ml-design.md)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Parity:
    windows: int
    max_difference: float  # of probabilities
    same_top1: float

    @property
    def passed(self) -> bool:
        return self.max_difference <= MAX_DIFFERENCE and self.same_top1 == 1.0


@dataclass(frozen=True)
class Variant:
    name: str
    threads: int
    size_mb: float
    window_ms: tuple[float, float]  # p50, p95 of one window
    minute_ms: tuple[float, float]
    macro_f1: float  # on validation windows, thresholds fitted on fp32
    macro_map: float


def onnx_predictor(path: Path, threads: int) -> Predict:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def predict(x: npt.NDArray[np.float32]) -> Array:
        logits: Array = session.run(None, {name: x})[0]
        return logits

    return predict


def torch_predictor(model: torch.nn.Module) -> Predict:
    model = model.cpu().eval()

    def predict(x: npt.NDArray[np.float32]) -> Array:
        with torch.inference_mode():
            logits: Array = model(torch.from_numpy(x)).numpy()
        return logits

    return predict


def compare(first: Array, second: Array) -> Parity:
    a, b = _sigmoid(first), _sigmoid(second)
    same = (a.argmax(axis=1) == b.argmax(axis=1)).mean()
    return Parity(len(a), float(np.abs(a - b).max()), float(same))


def measure(predict: Predict, x: npt.NDArray[np.float32], *, seconds: float) -> tuple[float, float]:
    """p50 and p95 in milliseconds. The first calls allocate memory, so they do not count."""
    for _ in range(3):
        predict(x)
    times: list[float] = []
    while sum(times) < seconds or len(times) < 20:
        started = time.perf_counter()
        predict(x)
        times.append(time.perf_counter() - started)
    p50, p95 = np.percentile(np.array(times) * 1000, [50, 95])
    return float(p50), float(p95)


class _Reader(CalibrationDataReader):
    """Shows the quantiser typical inputs, from which it learns the range of every layer."""

    def __init__(self, x: npt.NDArray[np.float32], name: str) -> None:
        self._items: Iterator[dict[str, Any]] = iter([{name: x[i : i + 1]} for i in range(len(x))])

    def get_next(self) -> dict[str, Any] | None:
        return next(self._items, None)


def quantise(model: Path, directory: Path, x: npt.NDArray[np.float32]) -> dict[str, Path]:
    """int8 variants: only the weights (dynamic), or weights and activations (static, QDQ)."""
    prepared = directory / "prepared.onnx"
    quant_pre_process(model, prepared, skip_symbolic_shape=True)
    dynamic, static = directory / "dynamic.onnx", directory / "static.onnx"
    # convolutions with unsigned weights only: the CPU provider has no other integer kernel
    quantize_dynamic(prepared, dynamic, weight_type=QuantType.QUInt8)
    quantize_static(
        prepared,
        static,
        _Reader(x, "features"),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    return {"ORT int8 dynamic": dynamic, "ORT int8 static": static}


def verify(
    checkpoint: Checkpoint, strategy: str, *, seconds: float
) -> tuple[Parity, list[Variant]]:
    cache = open_cache(
        load_recordings(), load_noise(), load_species(), checkpoint.preprocessing, strategy
    )
    val = CachedWindowDataset(cache, checkpoint.labels, "val")
    train = CachedWindowDataset(cache, checkpoint.labels, "train")
    x = _stack(val, range(len(val)))
    targets, masks = val.targets.numpy(), val.masks.numpy()

    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        thresholds = dict.fromkeys(checkpoint.labels, 0.5)
        export_package(checkpoint, directory, version="verify-0.0.0", thresholds=thresholds)
        fp32 = directory / MODEL_FILE
        some = x[_spread(len(x), PARITY_WINDOWS)]
        parity = compare(torch_predictor(checkpoint.model)(some), onnx_predictor(fp32, 1)(some))
        logger.info("parity: %s", parity)

        calibration = _stack(train, _spread(len(train), CALIBRATION_WINDOWS))
        files = {"ORT fp32": fp32, **quantise(fp32, directory, calibration)}
        reference = _sigmoid(_in_batches(onnx_predictor(fp32, 0), x))
        fitted = pick_thresholds(reference, targets, masks)

        variants = []
        for name, path in files.items():
            probabilities = _sigmoid(_in_batches(onnx_predictor(path, 0), x))
            f1 = per_class_scores(probabilities, targets, masks, fitted).macro_f1
            quality = (f1, macro_average_precision(probabilities, targets, masks))
            for threads in (1, 2):
                predict = onnx_predictor(path, threads)
                size = path.stat().st_size / 1e6
                variants.append(_variant(name, threads, size, predict, x, quality, seconds))
        weights = sum(p.numel() * p.element_size() for p in checkpoint.model.parameters()) / 1e6
        before = torch.get_num_threads()
        for threads in (1, 2):
            torch.set_num_threads(threads)
            predict = torch_predictor(checkpoint.model)
            quality = (variants[0].macro_f1, variants[0].macro_map)  # parity: the same model
            variants.append(_variant("PyTorch", threads, weights, predict, x, quality, seconds))
        torch.set_num_threads(before)
    return parity, variants


def _variant(
    name: str,
    threads: int,
    size_mb: float,
    predict: Predict,
    x: npt.NDArray[np.float32],
    quality: tuple[float, float],
    seconds: float,
) -> Variant:
    window = measure(predict, x[:1], seconds=seconds)
    minute = measure(predict, x[:MINUTE], seconds=seconds)
    variant = Variant(name, threads, size_mb, window, minute, *quality)
    logger.info("%s", variant)
    return variant


def report(name: str, parity: Parity, variants: Sequence[Variant]) -> str:
    base = {v.threads: v for v in variants if v.name == "ORT fp32"}
    lines = [
        f"# Паритет і швидкість: `{name}`",
        "",
        "> Згенеровано `python -m birdsound_ml.export.verify`. Час — медіана (p95) у мс на "
        "CPU MacBook Air M2; на сервері числа будуть іншими, важливе співвідношення.",
        "",
        "## PyTorch ↔ ONNX",
        "",
        f"На {parity.windows} вікнах val найбільша різниця ймовірностей — "
        f"{parity.max_difference:.1e} (дозволено {MAX_DIFFERENCE:.0e}), найімовірніший вид "
        f"збігся у {parity.same_top1:.0%}. **{'Пройдено' if parity.passed else 'НЕ пройдено'}.**",
        "",
        "## Швидкість",
        "",
        "| Варіант | Потоків | Розмір, МБ | 1 вікно | 1 хв аудіо | Прискорення | macro-F1 | macro-mAP |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        speedup = base[v.threads].minute_ms[0] / v.minute_ms[0]
        lines.append(
            f"| {v.name} | {v.threads} | {v.size_mb:.2f} | {v.window_ms[0]:.1f} "
            f"({v.window_ms[1]:.1f}) | {v.minute_ms[0]:.0f} ({v.minute_ms[1]:.0f}) "
            f"| {speedup:.2f}× | {v.macro_f1:.3f} | {v.macro_map:.3f} |"
        )
    good = [
        v
        for v in variants
        if "int8" in v.name
        and v.threads == 1
        and base[1].macro_f1 - v.macro_f1 <= MAX_F1_LOSS
        and base[1].minute_ms[0] / v.minute_ms[0] >= MIN_SPEEDUP
    ]
    rule = (
        f"macro-F1 падає не більш ніж на {MAX_F1_LOSS}, а швидкість зростає у ≥ {MIN_SPEEDUP} раза"
    )
    fastest = min(good, key=lambda v: v.minute_ms[0], default=None)
    verdict = f"беремо {fastest.name}" if fastest else "лишаємо fp32"
    lines += ["", f"**Рішення щодо int8:** {verdict}. Критерій: {rule} (один потік).", ""]
    return "\n".join(lines)


def _in_batches(predict: Predict, x: npt.NDArray[np.float32], size: int = 32) -> Array:
    return np.concatenate([predict(x[i : i + size]) for i in range(0, len(x), size)])


def _stack(dataset: CachedWindowDataset, rows: Sequence[int]) -> npt.NDArray[np.float32]:
    return np.stack([dataset[i][0].numpy() for i in rows])


def _spread(length: int, count: int) -> list[int]:
    """Evenly over the split: its rows are sorted by species."""
    return [int(i) for i in np.linspace(0, length - 1, min(count, length))]


def _sigmoid(logits: Array) -> Array:
    result: Array = 1.0 / (1.0 + np.exp(-logits))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seconds", type=float, default=2.0, help="per measurement")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_train_config(args.run_dir / "config.yaml")
    checkpoint = load_checkpoint(args.run_dir / "best.pt")
    parity, variants = verify(checkpoint, config.strategy, seconds=args.seconds)
    path = REPORTS_DIR / f"latency_{config.name}.md"
    path.write_text(report(config.name, parity, variants), encoding="utf-8")
    logger.info("%s", path)
    return 0 if parity.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
