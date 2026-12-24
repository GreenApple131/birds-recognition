"""Evaluate a run and write its report (P3-T4).

    uv run python -m birdsound_ml.evaluation.report ml/runs/<id> [--test]

Thresholds always come from the validation split. The test split is looked at only with
``--test``, for summary reports: every look that leads to a decision wears it out.

Output: ``ml/reports/<config name>.md`` with figures, ``metrics.json`` in the run directory.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import roc_auc_score

from birdsound_ml.data.feature_cache import FeatureCache, list_recordings, open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import Species, load_species
from birdsound_ml.evaluation.inference import RecordingPredictions, predict_recordings
from birdsound_ml.evaluation.metrics import (
    ClassScores,
    average_precisions,
    calibration,
    confusion_matrix,
    false_alarm_rate,
    macro_average_precision,
    per_class_scores,
    pick_thresholds,
    top_k_accuracy,
)
from birdsound_ml.paths import REPORTS_DIR
from birdsound_ml.plotting import BLUE, INK, MUTED, ORANGE, save, use_style
from birdsound_ml.training.checkpoint import Checkpoint, load_checkpoint
from birdsound_ml.training.config import load_train_config
from birdsound_ml.training.dataset import CachedWindowDataset
from birdsound_ml.training.device import default_device
from birdsound_ml.training.loop import Predictions, batches, predict

logger = logging.getLogger(__name__)

SPLIT_NAMES = {"val": "валідація", "test": "тест"}


@dataclass(frozen=True)
class SplitResult:
    """Everything the report says about one split."""

    split: str
    windows: Predictions  # the selected windows, as in training
    window_index: pd.DataFrame
    recordings: RecordingPredictions
    thresholds: npt.NDArray[np.floating]

    @property
    def scores(self) -> ClassScores:
        r = self.recordings
        return per_class_scores(r.probabilities, r.targets, r.masks, self.thresholds)

    def summary(self) -> dict[str, float]:
        w, r = self.windows, self.recordings
        is_noise = w.targets.sum(axis=1) == 0
        return {
            "recording_macro_f1": self.scores.macro_f1,
            "recording_macro_map": macro_average_precision(r.probabilities, r.targets, r.masks),
            "recording_top1": top_k_accuracy(r.probabilities, r.targets, 1),
            "recording_top3": top_k_accuracy(r.probabilities, r.targets, 3),
            "recording_false_alarms": false_alarm_rate(r.probabilities, r.targets, self.thresholds),
            "window_macro_map": macro_average_precision(w.probabilities, w.targets, w.masks),
            "window_ece": calibration(w.probabilities, w.targets, w.masks).error,
            "bird_or_noise_auc_model": _separation(is_noise, w.probabilities.max(axis=1)),
            "bird_or_noise_auc_loudness": _separation(
                is_noise, self.window_index["peak"].to_numpy()
            ),
        }


def evaluate(
    checkpoint: Checkpoint,
    cache: FeatureCache,
    splits: list[str],
    *,
    device: str,
    workers: int,
) -> list[SplitResult]:
    """``splits`` starts with "val": the thresholds are fitted there."""
    everything = list_recordings(load_recordings(), load_noise(), load_species())
    results: list[SplitResult] = []
    for split in splits:
        index = cache.index[cache.index["split"] == split]
        dataset = CachedWindowDataset(cache, checkpoint.labels, split)
        windows = predict(
            checkpoint.model.to(device), batches(dataset, 64), checkpoint.objective, device
        )
        recordings = predict_recordings(
            checkpoint.model,
            checkpoint.objective,
            [r for r in everything if r.split == split],
            checkpoint.preprocessing,
            checkpoint.labels,
            device=device,
            workers=workers,
        )
        thresholds = (
            results[0].thresholds
            if results
            else pick_thresholds(recordings.probabilities, recordings.targets, recordings.masks)
        )
        results.append(SplitResult(split, windows, index, recordings, thresholds))
        logger.info("%s: %s", split, _rounded(results[-1].summary()))
    return results


def _separation(is_noise: npt.NDArray[np.bool_], score: npt.NDArray[np.floating]) -> float:
    """AUC of telling noise from birds by one number, whichever direction works."""
    auc = float(roc_auc_score(is_noise, score))
    return max(auc, 1 - auc)


def _rounded(values: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 4) for key, value in values.items()}


# --- Figures ---


def draw_curves(history: pd.DataFrame, best_epoch: int) -> plt.Figure:
    figure, (left, right) = plt.subplots(1, 2, figsize=(8, 2.9))
    for column, name, colour in (("train_loss", "train", BLUE), ("val_loss", "val", ORANGE)):
        left.plot(history["epoch"], history[column], color=colour, label=name)
    left.set(title="Loss", xlabel="епоха", ylim=(0, None))
    left.legend()
    right.plot(history["epoch"], history["val_macro_map"], color=ORANGE)
    best = float(history["val_macro_map"][history["epoch"] == best_epoch].iloc[0])
    right.plot(best_epoch, best, "o", color=INK, markersize=6)
    right.annotate(
        f"епоха {best_epoch}: {best:.3f}",
        (best_epoch, best),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center",
    )
    right.set(title="macro-mAP на val (вікна)", xlabel="епоха", ylim=(0, 1))
    return figure


def draw_confusion(matrix: npt.NDArray[np.int64], names: list[str]) -> plt.Figure:
    share = matrix / matrix.sum(axis=1, keepdims=True)
    figure, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(matrix):
        if count:
            colour = "white" if share[row, column] > 0.55 else INK
            ax.text(column, row, str(count), ha="center", va="center", color=colour, fontsize=8)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="що назвала модель", ylabel="хто насправді")
    ax.grid(visible=False)
    return figure


def draw_calibration(windows: Predictions) -> plt.Figure:
    result = calibration(windows.probabilities, windows.targets, windows.masks)
    filled = result.count > 0
    figure, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.62, 0.54, "ідеал", color=MUTED, ha="center", fontsize=8, rotation=42)
    sizes = 12 + 160 * result.count[filled] / result.count.max()
    ax.plot(result.confidence[filled], result.accuracy[filled], color=BLUE)
    ax.scatter(result.confidence[filled], result.accuracy[filled], s=sizes, color=BLUE)
    ax.set(
        title=f"Чи можна вірити впевненості (ECE {result.error:.3f})",
        xlabel="впевненість моделі",
        ylabel="частка правильних",
        xlim=(0, 1.02),
        ylim=(0, 1.02),
    )
    return figure


# --- Text ---


def recall_by_sound(result: SplitResult) -> dict[str, tuple[int, float]]:
    """Recall on recordings with only songs and with only calls (risk R18)."""
    manifest = load_recordings().set_index("source_id")["vocalization_type"].fillna("")
    r = result.recordings
    kinds = [str(manifest.get(x.source_id, "")).lower() for x in r.recordings]
    found = ((r.probabilities >= result.thresholds) & (r.targets == 1)).any(axis=1)
    groups = {
        "song": np.array(["song" in k and "call" not in k for k in kinds]),
        "call": np.array(["call" in k and "song" not in k for k in kinds]),
    }
    return {name: (int(rows.sum()), float(found[rows].mean())) for name, rows in groups.items()}


def write_report(
    name: str, run_dir: Path, results: list[SplitResult], species: list[Species]
) -> Path:
    use_style()
    names = [s.uk for s in species]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    history = pd.read_json(run_dir / "history.jsonl", lines=True)
    last = results[-1]
    r = last.recordings
    matrix = confusion_matrix(r.probabilities, r.targets)
    save(draw_curves(history, meta["best_epoch"]), f"{name}_curves")
    save(draw_confusion(matrix, names), f"{name}_confusion")
    save(draw_calibration(last.windows), f"{name}_calibration")
    plt.close("all")

    summaries = [result.summary() for result in results]
    rows = {
        "**macro-F1**, записи": "recording_macro_f1",
        "macro-mAP, записи": "recording_macro_map",
        "macro-mAP, вікна": "window_macro_map",
        "Правильний вид на 1-му місці": "recording_top1",
        "Правильний вид серед перших трьох": "recording_top3",
        "Записи без птахів, де модель когось «почула»": "recording_false_alarms",
        "ECE (похибка впевненості), вікна": "window_ece",
        "Птах чи шум: AUC моделі": "bird_or_noise_auc_model",
        "Птах чи шум: AUC самої гучності": "bird_or_noise_auc_loudness",
    }
    head = "| Метрика | " + " | ".join(SPLIT_NAMES[x.split] for x in results) + " |"
    lines = [
        f"# Звіт: `{name}`",
        "",
        f"Запуск `{run_dir.name}`, найкраща епоха {meta['best_epoch']} із {len(history)}, "
        f"{meta['parameters']:,} параметрів, {meta['minutes']} хв. Файл створює "
        "`make report`, руками не редагувати.",
        "",
        "## Підсумок",
        "",
        head,
        "|---|" + "---|" * len(results),
        *(
            f"| {label} | " + " | ".join(f"{s[key]:.3f}" for s in summaries) + " |"
            for label, key in rows.items()
        ),
        "",
        "Пороги підібрано на валідації, тому її macro-F1 трохи завищений.",
        "",
        f"## По видах ({SPLIT_NAMES[last.split]}, записи)",
        "",
        "| Вид | Записів | Поріг | Precision | Recall | F1 | AP |",
        "|---|---|---|---|---|---|---|",
    ]
    scores = last.scores
    ap = average_precisions(r.probabilities, r.targets, r.masks)
    for i in np.argsort(scores.f1):
        lines.append(
            f"| {names[i]} | {scores.support[i]} | {last.thresholds[i]:.2f} | "
            f"{scores.precision[i]:.2f} | {scores.recall[i]:.2f} | {scores.f1[i]:.2f} | "
            f"{ap[i]:.2f} |"
        )
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    pairs = [np.unravel_index(k, errors.shape) for k in np.argsort(-errors, axis=None)[:8]]
    lines += [
        "",
        "Від найслабшого до найсильнішого. Precision — частка правильних серед названих, "
        "recall — частка знайдених.",
        "",
        "## Хто з ким плутається",
        "",
        *(
            f"- {names[a]} → {names[b]}: {errors[a, b]} із {matrix[a].sum()}"
            for a, b in pairs
            if errors[a, b] > 1
        ),
        "",
        f"![Матриця помилок](figures/{name}_confusion.png)",
        "",
        "## Пісня і крик",
        "",
        "| Тип звуку | Записів | Знайдено |",
        "|---|---|---|",
        *(
            f"| {kind} | {count} | {share:.0%} |"
            for kind, (count, share) in recall_by_sound(last).items()
        ),
        "",
        "## Як ішло навчання",
        "",
        f"![Криві навчання](figures/{name}_curves.png)",
        "",
        "## Чи можна вірити впевненості",
        "",
        f"![Калібрування](figures/{name}_calibration.png)",
        "",
        "Більша точка — більше вікон. Нижче діагоналі модель переоцінює себе.",
        "",
    ]
    path = REPORTS_DIR / f"{name}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a training run (P3-T4)")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--test", action="store_true", help="also look at the frozen test split")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_train_config(args.run_dir / "config.yaml")
    results = evaluate_run(args.run_dir, test=args.test, device=args.device, workers=args.workers)
    logger.info("%s", write_report(config.name, args.run_dir, results, load_species()))
    return 0


def evaluate_run(run_dir: Path, *, test: bool, device: str, workers: int) -> list[SplitResult]:
    """Evaluate the best epoch of a run and write its ``metrics.json``."""
    checkpoint = load_checkpoint(run_dir / "best.pt")
    config = load_train_config(run_dir / "config.yaml")
    species = load_species()
    if checkpoint.labels != [s.code for s in species]:
        raise ValueError("the model was trained on another list of species")
    cache = open_cache(
        load_recordings(),
        load_noise(),
        species,
        checkpoint.preprocessing,
        config.strategy,
    )
    splits = ["val", "test"] if test else ["val"]
    results = evaluate(checkpoint, cache, splits, device=device, workers=workers)
    write_metrics(run_dir, results, checkpoint.labels)
    return results


def write_metrics(run_dir: Path, results: list[SplitResult], codes: list[str]) -> None:
    """``metrics.json`` and the predictions, for the table of experiments and error analysis."""
    metrics: dict[str, Any] = {
        r.split: r.summary() | {f"recall_{k}": v for k, (_, v) in recall_by_sound(r).items()}
        for r in results
    }
    metrics["thresholds"] = dict(zip(codes, results[0].thresholds.tolist(), strict=True))
    metrics["per_species"] = {r.split: _per_species(r, codes) for r in results}
    for result in results:
        _save_predictions(run_dir / f"predictions_{result.split}.npz", result)
    text = json.dumps(metrics, indent=2) + "\n"
    (run_dir / "metrics.json").write_text(text, encoding="utf-8")


def _per_species(result: SplitResult, codes: list[str]) -> dict[str, dict[str, float]]:
    scores = result.scores
    return {
        code: {
            "precision": float(scores.precision[i]),
            "recall": float(scores.recall[i]),
            "f1": float(scores.f1[i]),
            "support": int(scores.support[i]),
        }
        for i, code in enumerate(codes)
    }


def _save_predictions(path: Path, result: SplitResult) -> None:
    """For error analysis and calibration without running the model again."""
    r = result.recordings
    np.savez_compressed(
        path,
        source_ids=np.array([recording.source_id for recording in r.recordings]),
        probabilities=r.probabilities,
        targets=r.targets,
        masks=r.masks,
        window_source_ids=r.windows["source_id"].to_numpy(dtype=str),
        window_starts_s=r.windows["start_s"].to_numpy(),
        window_probabilities=r.window_probabilities,
        cached_probabilities=result.windows.probabilities,
        cached_targets=result.windows.targets,
        cached_masks=result.windows.masks,
    )


if __name__ == "__main__":
    raise SystemExit(main())
