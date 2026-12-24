"""P7: helpers of the templates."""

import re
from pathlib import Path

import numpy as np
import pytest

from audio_core.waveform import outline
from birdsound_api.messages import error_message
from birdsound_api.rendering import clock, plural, ticks
from birdsound_api.settings import ApiSettings
from birdsound_common.settings import load_settings

TEMPLATES = Path(__file__).parents[2] / "apps/web/templates"


def test_clock() -> None:
    assert [clock(s) for s in (0, 7.9, 60, 83.4, 600)] == ["0:00", "0:07", "1:00", "1:23", "10:00"]


@pytest.mark.parametrize(
    ("count", "word"),
    [
        (1, "вид"),
        (2, "види"),
        (5, "видів"),
        (11, "видів"),
        (12, "видів"),
        (21, "вид"),
        (0, "видів"),
    ],
)
def test_plural(count: int, word: str) -> None:
    assert plural(count, "вид", "види", "видів") == word


@pytest.mark.parametrize("duration", [1.0, 4.2, 12.0, 59.0, 61.0, 600.0])
def test_time_axis(duration: float) -> None:
    labels = ticks(duration)
    assert labels[0] == 0
    assert labels[-1] <= duration
    assert len(labels) <= max(11, duration / 10 + 1)


def test_errors_name_the_real_limits(env_example: Path) -> None:
    settings = load_settings(ApiSettings, _env_file=env_example, max_upload_bytes=3 * 1024**2)
    assert "3 МБ" in error_message("file_too_large", settings)
    assert "10 хв" in error_message("duration_exceeded", settings)
    assert "через 20 с" in error_message("rate_limited", settings, retry_after_s=20)
    assert "через 2 хв" in error_message("rate_limited", settings, retry_after_s=61)
    assert error_message("no_such_code", settings)


def test_outline_finds_the_loud_moment() -> None:
    signal = np.zeros(32_000, dtype=np.float32)
    signal[16_000] = -0.5
    points = outline(signal, points=100)
    assert (len(points), points.index(100), sum(points)) == (100, 50, 100)
    assert outline(np.zeros(10, dtype=np.float32)) == [0] * 10


def test_a_form_without_htmx_does_not_put_its_fields_in_the_address() -> None:
    """A plain form is a GET: if the script failed to load, the password would be in the URL,
    and from there in the history of the browser and in access logs."""
    forms = [
        form
        for template in sorted(TEMPLATES.rglob("*.html"))
        for form in re.findall(r"<form\b[^>]*>", template.read_text(encoding="utf-8"))
    ]
    assert len(forms) >= 4
    for form in forms:
        target = re.search(r'hx-post="([^"]+)"', form)
        assert target, form
        assert 'method="post"' in form, form
        assert f' action="{target[1]}"' in form, form
