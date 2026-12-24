"""Two evaluated runs side by side: which species differ and which mistakes they share (P4-T5).

    uv run python -m birdsound_ml.evaluation.compare ml/runs/<ours> ml/runs/perch-2.0

A mistake that both make points at the recording or its label; a mistake of one of them points
at the model. Prints Markdown.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from birdsound_ml.data.species import load_species


@dataclass(frozen=True)
class Run:
    f1: dict[str, float]
    source_ids: npt.NDArray[np.str_]
    top: npt.NDArray[np.int64]  # the most probable species of every recording
    targets: npt.NDArray[np.float32]


def load(run_dir: Path, split: str) -> Run:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    with np.load(run_dir / f"predictions_{split}.npz") as file:
        order = np.argsort(file["source_ids"])
        return Run(
            f1={code: values["f1"] for code, values in metrics["per_species"][split].items()},
            source_ids=file["source_ids"][order],
            top=file["probabilities"][order].argmax(axis=1),
            targets=file["targets"][order],
        )


def mistakes(run: Run) -> npt.NDArray[np.bool_]:
    """Recordings of birds whose most probable species is not in them."""
    is_bird = run.targets.sum(axis=1) > 0
    result: npt.NDArray[np.bool_] = is_bird & (run.targets[np.arange(len(run.top)), run.top] == 0)
    return result


def compare(ours: Run, other: Run, names: list[str], codes: list[str]) -> str:
    if ours.source_ids.tolist() != other.source_ids.tolist():
        raise ValueError("the runs were evaluated on different recordings")
    lines = ["| Вид | F1, перша | F1, друга | Різниця |", "|---|---|---|---|"]
    for code, name in sorted(
        zip(codes, names, strict=True), key=lambda pair: ours.f1[pair[0]] - other.f1[pair[0]]
    ):
        a, b = ours.f1[code], other.f1[code]
        lines.append(f"| {name} | {a:.2f} | {b:.2f} | {a - b:+.2f} |")
    mine, theirs = mistakes(ours), mistakes(other)
    both = mine & theirs
    lines += [
        "",
        f"Перша відповідь хибна: перша модель — {mine.sum()}, друга — {theirs.sum()}, "
        f"обидві на тих самих записах — {both.sum()} "
        f"(з однаковою хибною відповіддю — {(both & (ours.top == other.top)).sum()}).",
        "",
        "| Спільна помилка: що в записі → що почули обидві | Записів | Приклади |",
        "|---|---|---|",
    ]
    same = np.flatnonzero(both & (ours.top == other.top))
    pairs = Counter((int(ours.targets[i].argmax()), int(ours.top[i])) for i in same)
    for (truth, answer), count in pairs.most_common(10):
        examples = [
            str(ours.source_ids[i])
            for i in same
            if (ours.targets[i].argmax(), ours.top[i]) == (truth, answer)
        ][:3]
        lines.append(f"| {names[truth]} → {names[answer]} | {count} | {', '.join(examples)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two evaluated runs")
    parser.add_argument("ours", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args(argv)
    species = load_species()
    print(
        compare(
            load(args.ours, args.split),
            load(args.other, args.split),
            [s.uk for s in species],
            [s.code for s in species],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
