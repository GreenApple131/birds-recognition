"""How often does a selected window really contain its species? (P2-T6)

    uv run python -m birdsound_ml.data.weak_labels annotated  # against human annotations
    uv run python -m birdsound_ml.data.weak_labels page       # build the listening page
    uv run python -m birdsound_ml.data.weak_labels score      # table from the saved ratings

``annotated`` uses the few xeno-canto recordings whose songs are marked in time. ``page``
writes ml/reports/listening.html: 50 recordings, the windows of S1 and S2 in random order,
without saying which strategy chose them. It saves the answers as weak_labels_ratings.csv.
"""

import argparse
import base64
import html
import io
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor
from audio_core.io import decode
from audio_core.windows import make_windows
from birdsound_common.settings import load_settings
from birdsound_ml.config import load_preprocessing
from birdsound_ml.data.downloader import Downloader
from birdsound_ml.data.manifest import audio_path, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.data.window_selection import STRATEGIES, select_windows, selection_config
from birdsound_ml.data.xc_client import quiet_http_logs
from birdsound_ml.paths import DATA_DIR, INTERIM_DIR, RAW_DIR, REPORTS_DIR
from birdsound_ml.plotting import show_mel, use_style
from birdsound_ml.settings import XenoCantoSettings

logger = logging.getLogger(__name__)

PAGE = REPORTS_DIR / "listening.html"
SAMPLE_FILE = REPORTS_DIR / "weak_labels_sample.csv"
RATINGS_FILE = REPORTS_DIR / "weak_labels_ratings.csv"
ANNOTATED_DIR = DATA_DIR / "audio" / "annotated"
MIN_OVERLAP_S = 0.5


@dataclass(frozen=True)
class Annotation:
    species: str  # Latin name
    start_s: float
    end_s: float


def parse_annotations(annotation_set: Any) -> list[Annotation]:
    """From the raw API record. An empty set arrives as a list, a filled one as an object."""
    if not isinstance(annotation_set, dict):
        return []
    return [
        Annotation(a["scientific_name"], float(a["start_time"]), float(a["end_time"]))
        for a in annotation_set.get("annotations", [])
        if a.get("start_time") is not None and a.get("end_time") is not None
    ]


def contains_species(
    annotations: Sequence[Annotation], latin: str, start_s: float, window_s: float
) -> bool:
    """At least half a second of the species is in the window, or one complete short call."""
    for a in annotations:
        overlap = min(a.end_s, start_s + window_s) - max(a.start_s, start_s)
        if (
            a.species == latin
            and overlap > 0
            and overlap >= min(MIN_OVERLAP_S, a.end_s - a.start_s)
        ):
            return True
    return False


def choose_all(
    signal: npt.NDArray[np.float32], config: PreprocessingConfig
) -> tuple[npt.NDArray[np.float32], dict[str, list[float]]]:
    """Windows of a recording and the starts that every strategy picks."""
    windows, starts = make_windows(signal, config)
    logmel = FeatureExtractor(selection_config(config))(windows).numpy()
    return windows, {
        s: starts[select_windows(logmel, starts, config, s)].tolist() for s in STRATEGIES
    }


# --- Automatic check against annotations ---


def annotated_recordings() -> list[tuple[dict[str, Any], str, list[Annotation]]]:
    """Raw records of our species, quality A/B, with their time annotations."""
    result = {}
    for s in load_species():
        for page in sorted((RAW_DIR / "xc" / s.code).glob("*/*.json")):
            for record in json.loads(page.read_text(encoding="utf-8")).get("recordings", []):
                annotations = parse_annotations(record.get("annotation-set"))
                if any(a.species == s.latin for a in annotations) and record["q"] in ("A", "B"):
                    result[record["id"]] = (record, s.latin, annotations)
    return [result[key] for key in sorted(result)]


def score_annotated(config: PreprocessingConfig) -> pd.DataFrame:
    downloader = Downloader(load_settings(XenoCantoSettings).xc_user_agent, min_interval_s=0.5)
    rows = []
    try:
        for record, latin, annotations in annotated_recordings():
            path = ANNOTATED_DIR / f"XC{int(record['id'])}"
            if not path.exists():
                downloader.fetch(record["file"], path)
            _, chosen = choose_all(decode(path), config)
            for strategy, starts in chosen.items():
                hits = [contains_species(annotations, latin, s, config.window_s) for s in starts]
                rows.append(
                    {
                        "source_id": path.name,
                        "species": latin,
                        "strategy": strategy,
                        "windows": len(hits),
                        "hits": sum(hits),
                    }
                )
    finally:
        downloader.close()
    return pd.DataFrame(rows)


# --- Listening page ---


def sample_windows(chosen: dict[str, dict[str, list[float]]], n: int, seed: int) -> pd.DataFrame:
    """``n`` recordings; from each, one random window of every strategy (a paired design)."""
    rng = np.random.default_rng(seed)
    rows = [
        {"strategy": strategy, "source_id": source_id, "start_s": float(rng.choice(starts))}
        for source_id in sorted(rng.choice(sorted(chosen), n, replace=False).tolist())
        for strategy, starts in sorted(chosen[source_id].items())
    ]
    return pd.DataFrame(rows)


def rating_table(sample: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: counts of yes/no/unsure and the share of yes among the decided ones."""
    merged = sample.merge(ratings, on=["source_id", "start_s"], how="inner")
    table = pd.crosstab(merged["strategy"], merged["rating"])
    table = table.reindex(columns=["yes", "no", "unsure"], fill_value=0)
    return table.assign(share=table["yes"] / (table["yes"] + table["no"]))


def build_page(config: PreprocessingConfig, n: int = 50, seed: int = 0) -> int:
    """Write the page and the sample; return the number of distinct windows to rate."""
    use_style()
    names = {s.code: f"{s.uk} ({s.latin})" for s in load_species()}
    recordings = load_recordings().set_index("source_id")
    train = recordings[recordings["split"] == "train"]
    drawn = train.sample(n, random_state=seed)
    clips: dict[tuple[str, float], str] = {}
    chosen: dict[str, dict[str, list[float]]] = {}
    windows_of = {}
    for source_id, row in drawn.iterrows():
        windows, picks = choose_all(decode(audio_path(row["local_path"])), config)
        chosen[str(source_id)] = {s: picks[s] for s in ("S1", "S2")}
        windows_of[str(source_id)] = windows
    sample = sample_windows(chosen, n, seed)
    sample.to_csv(SAMPLE_FILE, index=False)
    for source_id, start in sample[["source_id", "start_s"]].drop_duplicates().to_numpy().tolist():
        window = windows_of[source_id][round(start / config.hop_s)]
        clips[(source_id, start)] = _card(
            source_id, start, window, train.loc[source_id], names, config
        )
    order = np.random.default_rng(seed).permutation(len(clips))
    cards = [list(clips.values())[i] for i in order]
    PAGE.write_text(_PAGE.replace("{{cards}}", "\n".join(cards)), encoding="utf-8")
    return len(cards)


def _card(
    source_id: str,
    start: float,
    window: npt.NDArray[np.float32],
    row: "pd.Series[Any]",
    names: dict[str, str],
    config: PreprocessingConfig,
) -> str:
    title = html.escape(names[row["species_code"]])
    credit = html.escape(row["attribution"])
    kind = "" if pd.isna(row["vocalization_type"]) else html.escape(row["vocalization_type"])
    return f"""<article data-id="{source_id}" data-start="{start}">
<h2>{title}</h2><p>{kind}</p>
<img alt="Спектрограма вікна" src="data:image/png;base64,{_spectrogram_png(window, config)}">
<audio controls preload="none" src="data:audio/mpeg;base64,{_mp3(window, config)}"></audio>
<div class="answers"><button data-value="yes">Чути</button><button data-value="no">Не чути</button>
<button data-value="unsure">Не впевнений(-а)</button></div>
<footer><a href="{html.escape(row["url"])}">{credit}</a>, з {start:g} с</footer></article>"""


def _mp3(window: npt.NDArray[np.float32], config: PreprocessingConfig) -> str:
    # Same loudness for all clips: quiet ones are judged by content, not by volume
    peak = float(np.abs(window).max()) or 1.0
    command = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(config.sample_rate), "-ac", "1"]
    command += ["-i", "-", "-b:a", "96k", "-f", "mp3", "-"]
    audio = (window * (0.7 / peak)).astype("<f4").tobytes()
    result = subprocess.run(command, input=audio, capture_output=True, check=True)
    return base64.b64encode(result.stdout).decode()


def _spectrogram_png(window: npt.NDArray[np.float32], config: PreprocessingConfig) -> str:
    feature = FeatureExtractor(selection_config(config))(window[None])[0, 0].numpy()
    figure, ax = plt.subplots(figsize=(5, 1.9))
    show_mel(ax, feature, config, vmin=float(feature.max()) - 60)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=80)
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode()


_PAGE = """<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>Чи чути птаха?</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#191919}
header{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:1}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px;margin-top:16px}
article{border:1px solid #ddd;border-radius:8px;padding:12px}
article[data-rating]{border-color:#257de0;background:#f4f9ff}
h2{font-size:16px;margin:0}p{margin:0;color:#666}img,audio{width:100%}
.answers{display:flex;gap:8px;margin:8px 0}
button{flex:1;padding:8px;border:1px solid #999;border-radius:6px;background:#fff;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#257de0;border-color:#257de0;color:#fff}
footer{font-size:12px;color:#666;overflow-wrap:anywhere}
</style></head><body>
<header><strong>Чи чути названий вид у цих 5 секундах?</strong> Достатньо одного чіткого звуку.
Оцінено <span id="done">0</span> із <span id="all"></span>.
<button id="save" style="flex:none">Зберегти CSV</button><br>
Поклади файл у <code>ml/reports/weak_labels_ratings.csv</code>, потім запусти
<code>uv run python -m birdsound_ml.data.weak_labels score</code>.</header>
<main>{{cards}}</main>
<script>
const key = "weak-labels", cards = [...document.querySelectorAll("article")];
let ratings = {};
try { ratings = JSON.parse(localStorage.getItem(key)) || {}; } catch {}
const id = c => c.dataset.id + "," + c.dataset.start;
function show() {
  for (const c of cards) {
    const value = ratings[id(c)];
    if (value) c.dataset.rating = value;
    for (const b of c.querySelectorAll("button")) b.setAttribute("aria-pressed", b.dataset.value === value);
  }
  done.textContent = cards.filter(c => ratings[id(c)]).length;
  all.textContent = cards.length;
}
const done = document.getElementById("done"), all = document.getElementById("all");
document.querySelector("main").addEventListener("click", e => {
  if (!e.target.dataset.value) return;
  ratings[id(e.target.closest("article"))] = e.target.dataset.value;
  try { localStorage.setItem(key, JSON.stringify(ratings)); } catch {}
  show();
});
document.getElementById("save").addEventListener("click", () => {
  const rows = cards.filter(c => ratings[id(c)]).map(c => id(c) + "," + ratings[id(c)]);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["source_id,start_s,rating\\n" + rows.join("\\n") + "\\n"]));
  link.download = "weak_labels_ratings.csv";
  link.click();
});
show();
</script></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the window selection (P2-T6)")
    parser.add_argument("command", choices=["annotated", "page", "score"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    quiet_http_logs()
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    if args.command == "page":
        count = build_page(load_preprocessing())
        logger.info("%d windows to rate: open %s", count, PAGE)
    elif args.command == "annotated":
        result = score_annotated(load_preprocessing())
        result.to_csv(INTERIM_DIR / "weak_labels_annotated.csv", index=False)
        total = result.groupby("strategy")[["windows", "hits"]].sum()
        # Per recording as well: a five-minute file must not outweigh ten short ones
        share = (result["hits"] / result["windows"]).groupby(result["strategy"]).mean()
        table = total.assign(share=total["hits"] / total["windows"], share_per_recording=share)
        logger.info("%d recordings\n%s", result["source_id"].nunique(), table.round(3))
    else:
        if not RATINGS_FILE.exists():
            logger.error("no %s: rate the windows on %s first", RATINGS_FILE.name, PAGE.name)
            return 1
        logger.info("%s", rating_table(pd.read_csv(SAMPLE_FILE), pd.read_csv(RATINGS_FILE)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
