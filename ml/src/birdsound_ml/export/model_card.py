"""``model_card.md`` of a package: what the model is for, and where it fails (P5-T5)."""

import json
from pathlib import Path

import pandas as pd

from audio_core.model_package import ModelConfig
from birdsound_ml.data.species import Species
from birdsound_ml.training.config import ModelConfig as Architecture
from birdsound_ml.training.config import load_train_config

_REPOSITORY = "https://github.com/GreenApple131/birds-recognition"


def write_model_card(
    directory: Path,
    config: ModelConfig,
    run_dir: Path,
    recordings: pd.DataFrame,
    species: list[Species],
) -> Path:
    """Everything is read from the run and the manifest: a card written by hand grows old."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if "test" not in metrics:
        raise ValueError("no test metrics: run make report RUN=... ARGS=--test first")
    test, per_species = metrics["test"], metrics["per_species"]["test"]
    train = recordings[recordings["split"] == "train"]
    names = {s.code: s.uk for s in species}
    training = load_train_config(run_dir / "config.yaml")

    lines = [
        f"# Модель `{config.version}`",
        "",
        f"Навчальний запуск `{run_dir.name}`, код — коміт `{meta['git_sha'][:7]}` "
        f"[репозиторію]({_REPOSITORY}).",
        "",
        "## Для чого вона і для чого ні",
        "",
        f"Визначає за звуком {len(config.labels)} видів птахів, поширених в Україні, у записах "
        "до 10 хв. Навчальний проєкт: не для наукового моніторингу, не для рішень, від яких "
        "щось залежить. Відсутність виду у відповіді не означає, що його там немає.",
        "",
        "## Дані",
        "",
        f"- **Птахи:** {len(recordings)} записів xeno-canto з Європи, у навчанні {len(train)} "
        f"від {train['recordist'].nunique()} авторів. Один автор — лише в одній частині.",
        "- **Не птахи:** ff1010bird та ESC-50.",
        f"- **Мітки слабкі:** автор підписав запис, а не секунди. Вікна для навчання відібрано "
        f"стратегією {training.strategy}.",
        f"- **Маніфести (SHA-256):** птахи `{meta['manifests']['recordings'][:16]}`, шум "
        f"`{meta['manifests']['noise'][:16]}`; тестова частина `{meta['test_split_hash'][:16]}`.",
        "",
        "## Препроцесинг і модель",
        "",
        f"- Архітектура `{config.architecture}`, {meta['parameters']:,} параметрів, найкраща "
        f"епоха {meta['best_epoch']}.",
        f"- Початкові ваги: {_origin(training.model)}.",
        f"- Параметри навчання: `ml/configs/train/{training.name}.yaml`, seed {training.seed}.",
        f"- Препроцесинг `{config.config_hash[:16]}`; усі параметри — у `config.json` поруч.",
        f"- Калібрування: температура {config.temperature:.2f}.",
        "",
        "## Якість на тесті (цілі записи)",
        "",
        "| macro-F1 | macro-mAP | Вид на 1-му місці | Хибні тривоги на шумі | ECE (вікна) |",
        "|---|---|---|---|---|",
        f"| **{test['recording_macro_f1']:.3f}** | {test['recording_macro_map']:.3f} "
        f"| {test['recording_top1']:.0%} | {test['recording_false_alarms']:.1%} "
        f"| {test['window_ece']:.3f} |",
        "",
        "| Вид | Записів | Поріг | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for code in sorted(config.labels, key=lambda c: per_species[c]["f1"]):
        p = per_species[code]
        lines.append(
            f"| {names[code]} | {p['support']} | {config.thresholds[code]:.2f} "
            f"| {p['precision']:.2f} | {p['recall']:.2f} | {p['f1']:.2f} |"
        )
    lines += [
        "",
        "## Відомі обмеження",
        "",
        f"- **Крики розпізнає гірше за пісні:** знайдено {test['recall_call']:.0%} записів лише з "
        f"криками проти {test['recall_song']:.0%} лише з піснями.",
        "- **Інші види** (яких немає у списку) може назвати схожим знайомим видом.",
        "- **Кілька птахів одночасно:** часто називає не всіх, особливо тихіших.",
        "- **Телефонні записи:** навчено на записах аматорів, часто з доброю технікою. На "
        "телефоні якість, імовірно, нижча; ще не виміряно.",
        "- **Впевненість** — оцінка моделі, а не точна ймовірність.",
        "",
        "## Ліцензії",
        "",
        "Записи у навчанні за ліцензією (автори — у маніфесті "
        "`ml/data/manifests/recordings.parquet`):",
        "",
        "| Ліцензія | Записів |",
        "|---|---|",
    ]
    lines += [f"| {name} | {count} |" for name, count in train["license"].value_counts().items()]
    path = directory / "model_card.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _origin(model: Architecture) -> str:
    if model.architecture == "birdcnn":
        return "випадкові, навчено з нуля"
    return "ImageNet (фотографії) з бібліотеки timm, донавчено на птахах"
