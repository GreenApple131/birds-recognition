"""Comments of strangers must stay text in a spreadsheet, whatever separator it splits by."""

import csv
import io

import pytest

from birdsound_ml.data.export_feedback import harmless

FORMULA_START = tuple("=+-@")


@pytest.mark.parametrize(
    "comment",
    [
        "=1+1",
        "  =1+1",
        "x;=1+1;",  # Excel with a Ukrainian locale separates columns by semicolons
        "x\t=1+1",
        "x\n=1+1",
        "x\r\n=1+1",
        "x\u2028=1+1",
        'x";=1+1;"',
        "x,=1+1",
        "＝1+1",  # full-width: some locales read it as "="
    ],
)
@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_no_cell_starts_as_a_formula(comment: str, separator: str) -> None:
    target = io.StringIO()
    csv.writer(target).writerow((1, harmless(comment), "2026-12-24"))
    rows = list(csv.reader(io.StringIO(target.getvalue()), delimiter=separator))
    assert len(rows) == 1
    for cell in rows[0]:
        assert not cell.lstrip().startswith((*FORMULA_START, "＝")), rows


def test_ordinary_comment_stays_readable() -> None:
    assert harmless("Схоже на дрозда, 2 рази") == "Схоже на дрозда, 2 рази"
    assert harmless(None) is None
    assert harmless("") == ""
