"""P1-T2: inclusion criteria, replacement from the reserve, the committed species list."""

import pandas as pd
import pytest

from birdsound_ml.data.select_species import Criteria, choose, species_table
from birdsound_ml.data.species import Species, load_species


def recordings(code: str, n: int, authors: int, seconds: float = 60, **extra: object) -> list[dict]:
    row = {
        "species_code": code,
        "status": "identified",
        "quality": "A",
        "license": "CC BY 4.0",
        "file_url": "https://example.org/1",
        "duration_s": seconds,
        "allows_derivatives": True,
    }
    return [row | {"xc_id": i, "recordist": f"r{i % authors}"} | extra for i in range(n)]


def species(latin: str, reserve: bool = False) -> Species:
    code = latin.lower().replace(" ", "_")
    return Species(code=code, latin=latin, uk="x", en="x", reserve=reserve)


@pytest.mark.parametrize(
    ("n", "authors", "seconds", "extra", "passes"),
    [
        (80, 20, 60, {}, True),
        (79, 20, 60, {}, False),
        (80, 19, 60, {}, False),
        (80, 20, 20, {}, False),  # 26.7 min
        (500, 50, 60, {"quality": "C"}, False),
        (500, 50, 60, {"status": "questioned"}, False),
    ],
)
def test_criteria(n: int, authors: int, seconds: float, extra: dict, passes: bool) -> None:
    table = species_table(pd.DataFrame(recordings("a_b", n, authors, seconds, **extra)), Criteria())

    assert bool(table.loc["a_b", "passes"]) is passes


def test_author_cap_reveals_one_dominant_author() -> None:
    rows = recordings("a_b", 1000, 1) + recordings("a_b", 30, 30)

    table = species_table(pd.DataFrame(rows), Criteria())

    assert table.loc["a_b", "usable"] == 1030
    assert table.loc["a_b", "capped"] == 10 + 29  # author r0 is in both groups


def test_failed_species_replaced_in_place_by_first_good_reserve() -> None:
    candidates = [
        species("Aa aa"),
        species("Bb bb"),
        species("Cc cc", True),
        species("Dd dd", True),
    ]
    passes = {"aa_aa": False, "bb_bb": True, "cc_cc": False, "dd_dd": True}

    assert [s.code for s in choose(candidates, passes)] == ["dd_dd", "bb_bb"]
    with pytest.raises(ValueError, match="no reserve"):
        choose(candidates[:1], passes)


def test_committed_species_list() -> None:
    final = load_species()

    assert len(final) == 15
    assert final[0].code == "parus_major"  # order = model output index, must not change
    assert final[-1].code == "hirundo_rustica"
