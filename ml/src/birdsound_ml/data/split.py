"""Assign train/val/test once, without leakage, and freeze the result (P1-T5).

    uv run python -m birdsound_ml.data.split          # make the split; refuses if it exists
    uv run python -m birdsound_ml.data.split --check  # verify the frozen split

The group is the *author*: one author means one microphone, one place and often one bird, so
a model tested on an author it was trained on is tested on recognising that author.
"""

import argparse
import hashlib
import logging
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from birdsound_ml.data.manifest import load_noise, load_recordings, save_noise, save_recordings
from birdsound_ml.paths import MANIFESTS_DIR

logger = logging.getLogger(__name__)

HASH_FILE = MANIFESTS_DIR / "TEST_SPLIT_HASH"
SEED = 42
FOLDS = 20  # 5 % each: 3 for test, 3 for val, 14 for train = 70/15/15
TEST_FOLDS = range(0, 3)
VAL_FOLDS = range(3, 6)
DOMINANT_SHARE = 0.30


class SplitFrozenError(Exception):
    """The split exists. A new test set would make all earlier results incomparable."""


def assign_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Fill ``split``, stratified by species and grouped by author."""
    author = author_groups(df["recordist"])
    per_author = df.groupby(["species_code", author])["source_id"].transform("size")
    share = per_author / df.groupby("species_code")["source_id"].transform("size")
    dominant = author.isin(set(author[share > DOMINANT_SHARE]))
    return df.assign(split=_assign(df["source_id"], df["species_code"], author, dominant))


def assign_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Fill ``split``, stratified by source and category, grouped by the original recording."""
    strata = df["source"] + "/" + df["category"].fillna("")
    nobody = pd.Series(False, index=df.index)
    return df.assign(split=_assign(df["source_id"], strata, df["group"], nobody))


def author_groups(recordist: pd.Series) -> pd.Series:
    """One label per person, however the name is written and whoever else is credited.

    Names are compared as sets of words without case, diacritics and punctuation. Two entries
    belong together if they share a co-author, or if one name is contained in the other
    ("Olivier Swift" in "Olivier Swift Marie Dupont"). Names of one word are too ambiguous
    for that and match only as a whole. Merging too much costs nothing but balance; merging
    too little is a leak.
    """
    people = {entry: _people(entry) for entry in recordist.unique()}
    parent = {entry: entry for entry in people}

    def root(entry: str) -> str:
        while parent[entry] != entry:
            entry = parent[entry]
        return entry

    entries = sorted(people)
    for i, a in enumerate(entries):
        for b in entries[:i]:
            if _same_person(people[a], people[b]):
                parent[root(a)] = root(b)
    return recordist.map(root)


def _people(entry: str) -> list[frozenset[str]]:
    """Word sets of the whole entry and of each co-author in it."""
    ascii_text = unicodedata.normalize("NFKD", entry.translate(_LETTERS))
    plain = "".join(c for c in ascii_text if not unicodedata.combining(c)).casefold()
    parts = [frozenset(re.findall(r"\w+", part)) for part in _SEPARATORS.split(plain)]
    whole = frozenset(re.findall(r"\w+", plain))
    return [whole, *(part for part in parts if len(part) > 1)]


def _same_person(a: list[frozenset[str]], b: list[frozenset[str]]) -> bool:
    if a[0] == b[0]:
        return True
    return any(len(x) > 1 and len(y) > 1 and (x <= y or y <= x) for x in a for y in b)


# Letters that Unicode does not decompose into a base letter and an accent
_LETTERS = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ß": "ss", "đ": "d", "ı": "i"})
_SEPARATORS = re.compile(r"[,;/&+()]|\b(?:and|und|et|y|en|och|og|with)\b")


def _assign(ids: pd.Series, strata: pd.Series, groups: pd.Series, to_train: pd.Series) -> pd.Series:
    # Sorted by id, so that the result depends on the data and not on the row order
    pool = ids[~to_train].sort_values().index
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    split = pd.Series("train", index=ids.index)
    for fold, (_, members) in enumerate(folds.split(pool, strata[pool], groups[pool])):
        if fold in TEST_FOLDS:
            split[pool[members]] = "test"
        elif fold in VAL_FOLDS:
            split[pool[members]] = "val"
    return split


def leaks(df: pd.DataFrame, key: str) -> list[str]:
    """Values of ``key`` that occur in more than one split (authors: as persons, not as strings)."""
    values = author_groups(df[key]) if key == "recordist" else df[key]
    splits_per_value = df["split"].groupby(values).nunique()
    return [str(v) for v in splits_per_value.index[splits_per_value > 1]]


def frozen_test_hash(recordings: pd.DataFrame, noise: pd.DataFrame) -> str:
    """SHA-256 of the test rows: which files, which bytes, which labels."""
    lines = []
    for df, label in ((recordings, recordings["species_code"]), (noise, "noise")):
        rows = df.assign(label=label).query("split == 'test'")
        lines += (rows["source_id"] + " " + rows["label"] + " " + rows["sha256"]).tolist()
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def write_split(*, force: bool) -> None:
    if HASH_FILE.exists() and not force:
        raise SplitFrozenError(f"{HASH_FILE.name} exists: the split is frozen (--force to redo)")
    recordings = assign_recordings(load_recordings())
    noise = assign_noise(load_noise())
    save_recordings(recordings)
    save_noise(noise)
    HASH_FILE.write_text(frozen_test_hash(recordings, noise) + "\n", encoding="utf-8")


def report(recordings: pd.DataFrame, noise: pd.DataFrame) -> str:
    order = ["train", "val", "test"]
    count = pd.crosstab(recordings["species_code"], recordings["split"])[order]
    author = author_groups(recordings["recordist"])
    authors = author.groupby([recordings["species_code"], recordings["split"]]).nunique()
    table = count.join(authors.unstack()[order].add_prefix("authors_"))
    return f"{table.to_string()}\n\nnoise:\n{pd.crosstab(noise['source'], noise['split'])[order]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make or check the frozen split (P1-T5)")
    parser.add_argument("--check", action="store_true", help="only verify the existing split")
    parser.add_argument("--force", action="store_true", help="replace a frozen split")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.check:
        write_split(force=args.force)
    recordings, noise = load_recordings(), load_noise()
    logger.info("%s", report(recordings, noise))
    problems = leaks(recordings, "recordist") + leaks(noise, "group")
    if frozen_test_hash(recordings, noise) != HASH_FILE.read_text(encoding="utf-8").strip():
        problems.append("the test split differs from TEST_SPLIT_HASH")
    for problem in problems:
        logger.error("LEAK OR CHANGE: %s", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
