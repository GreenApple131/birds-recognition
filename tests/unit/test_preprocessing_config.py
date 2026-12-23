"""PreprocessingConfig: one object with every DSP parameter, identified by its hash."""

import pytest
from pydantic import ValidationError

from audio_core.config import PreprocessingConfig


def test_hash_survives_a_restart() -> None:
    """A literal, not a second call: Python's own hash() also agrees with itself within a run.

    If this fails, a default changed: every cached feature and trained model is now stale.
    """
    assert PreprocessingConfig().config_hash.startswith("4a11113179d75558")
    assert PreprocessingConfig().feature_hash.startswith("9e36daca7faa5def")


def test_hash_ignores_key_order_and_number_spelling() -> None:
    a = PreprocessingConfig.model_validate({"n_mels": 64, "fmin": 150})
    b = PreprocessingConfig.model_validate({"fmin": 150.0, "n_mels": 64})
    assert a.config_hash == b.config_hash


@pytest.mark.parametrize(
    "change", [{"n_mels": 64}, {"fmin": 50.0}, {"window_s": 3.0}, {"frontend": "pcen"}]
)
def test_any_feature_parameter_changes_both_hashes(change: dict[str, object]) -> None:
    base, other = PreprocessingConfig(), PreprocessingConfig.model_validate(change)
    assert other.config_hash != base.config_hash
    assert other.feature_hash != base.feature_hash


def test_normalisation_changes_the_model_hash_but_keeps_the_feature_cache_valid() -> None:
    """The cache stores features before normalisation, so new statistics must not discard it."""
    base = PreprocessingConfig()
    fitted = base.with_normalisation(mean=-40.0, std=15.0)
    assert (fitted.norm_mean, fitted.norm_std) == (-40.0, 15.0)
    assert fitted.config_hash != base.config_hash
    assert fitted.feature_hash == base.feature_hash


def test_peak_subtraction_changes_the_model_hash_but_keeps_the_feature_cache_valid() -> None:
    """It is applied when a window is read, so both variants can train from one cache."""
    base, other = PreprocessingConfig(), PreprocessingConfig(subtract_peak=False)
    assert other.config_hash != base.config_hash
    assert other.feature_hash == base.feature_hash


def test_json_round_trip_keeps_the_hash() -> None:
    config = PreprocessingConfig(n_mels=96).with_normalisation(mean=-41.25, std=13.5)
    restored = PreprocessingConfig.model_validate_json(config.model_dump_json())
    assert restored.config_hash == config.config_hash


def test_model_input_shape() -> None:
    assert PreprocessingConfig().feature_shape == (1, 128, 501)


@pytest.mark.parametrize(
    "bad",
    [
        {"n_mel": 64},  # a typo must not silently mean "use the default"
        {"fmax": 17_000.0},  # above Nyquist
        {"fmin": 14_000.0},
        {"win_length": 4096},  # longer than n_fft
        {"hop_s": 0.0},
        {"hop_s": 6.0},  # gaps between windows: birds in them would be missed
        {"norm_mean": -40.0},  # without std
        {"norm_mean": -40.0, "norm_std": 15.0},  # of which features?
    ],
)
def test_impossible_parameters_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PreprocessingConfig.model_validate(bad)


def test_statistics_of_other_features_are_rejected() -> None:
    """Log-mel statistics on PCEN features give a constant input, and nothing would crash."""
    fitted = PreprocessingConfig().with_normalisation(mean=-40.0, std=15.0)
    with pytest.raises(ValidationError, match="fitted on other features"):
        PreprocessingConfig.model_validate(fitted.model_dump() | {"frontend": "pcen"})


def test_statistics_fitted_after_peak_subtraction_are_rejected_without_it() -> None:
    fitted = PreprocessingConfig().with_normalisation(mean=-50.0, std=15.0)
    with pytest.raises(ValidationError, match="fitted on other features"):
        PreprocessingConfig.model_validate(fitted.model_dump() | {"subtract_peak": False})


def test_zero_std_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PreprocessingConfig().with_normalisation(mean=-40.0, std=0.0)
