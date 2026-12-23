"""Log-mel and PCEN: correct on signals with a known answer, and equal to librosa."""

from collections.abc import Callable

import librosa
import numpy as np
import pytest
import torch

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor, normalise, pcen
from audio_core.io import decode

CONFIG = PreprocessingConfig()
SR = CONFIG.sample_rate
N = CONFIG.window_samples
TIME = np.arange(N) / SR

# Centres of the triangular mel filters, computed independently of the code under test
MEL_CENTRES = librosa.mel_frequencies(CONFIG.n_mels + 2, fmin=CONFIG.fmin, fmax=CONFIG.fmax)[1:-1]


def tone(freq: float, amplitude: float = 0.5) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * freq * TIME)).astype(np.float32)


def chirp(start: float, stop: float) -> np.ndarray:
    phase = 2 * np.pi * (start * TIME + (stop - start) * TIME**2 / (2 * TIME[-1]))
    return (0.5 * np.sin(phase)).astype(np.float32)


def noise(level: float = 0.1) -> np.ndarray:
    return (level * np.random.default_rng(0).standard_normal(N)).astype(np.float32)


def extract(*signals: np.ndarray, config: PreprocessingConfig = CONFIG) -> np.ndarray:
    return FeatureExtractor(config)(np.stack(signals)).numpy()


def librosa_mel(signal: np.ndarray, power: float) -> np.ndarray:
    return librosa.feature.melspectrogram(
        y=signal,
        sr=SR,
        n_fft=CONFIG.n_fft,
        hop_length=CONFIG.hop_length,
        n_mels=CONFIG.n_mels,
        fmin=CONFIG.fmin,
        fmax=CONFIG.fmax,
        power=power,
    )


def assert_equal_decibels(actual: np.ndarray, expected: np.ndarray) -> None:
    """Within 0.002 dB near the peak, up to 0.012 dB at 80 dB below it.

    Two float32 errors remain. Tiny weights at the edges of the mel filters are off by up to
    0.14 %, whatever the level. The FFT error is a fixed share (~1e-7) of the largest
    amplitude, so relative to a quiet bin it grows by 10 with every 20 dB, and it depends on
    the CPU: machines of one CI pool gave 0.0015 and 0.0024 dB for the same signal.
    """
    below_peak = expected.max() - expected
    tolerance = 2e-3 + 1e-6 * 10 ** (below_peak / 20)
    excess = np.abs(actual - expected) - tolerance
    assert excess.max() <= 0


# --- Shape and parity with librosa ---


@pytest.mark.parametrize("frontend", ["logmel", "pcen"])
def test_five_seconds_become_the_model_input_shape(frontend: str) -> None:
    config = PreprocessingConfig.model_validate({"frontend": frontend})
    features = FeatureExtractor(config)(np.stack([noise(), tone(1000)]))
    assert features.shape == (2, 1, 128, 501)
    assert features.shape[1:] == config.feature_shape
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()


SIGNALS: dict[str, Callable[[], np.ndarray]] = {
    "tone": lambda: tone(4000),
    "chirp": lambda: chirp(1000, 8000),
    "noise": noise,
}


@pytest.mark.parametrize("name", SIGNALS)
def test_logmel_equals_librosa(name: str) -> None:
    signal = SIGNALS[name]()
    expected = librosa.power_to_db(librosa_mel(signal, 2.0), ref=1.0, amin=1e-10, top_db=80.0)
    assert_equal_decibels(extract(signal)[0, 0], expected)


def test_logmel_equals_librosa_after_an_mp3_round_trip(make_audio) -> None:
    signal = decode(make_audio("a.mp3", freq=3000, seconds=5.5))[:N]
    expected = librosa.power_to_db(librosa_mel(signal, 2.0), ref=1.0, amin=1e-10, top_db=80.0)
    assert_equal_decibels(extract(signal)[0, 0], expected)


@pytest.mark.parametrize("name", SIGNALS)
def test_pcen_equals_librosa(name: str) -> None:
    """Same mel input for both: in empty bins PCEN amplifies the rounding noise of the FFT."""
    mel = (librosa_mel(SIGNALS[name](), 1.0) * 2**31).astype(np.float32)
    expected = librosa.pcen(mel.astype(np.float64), sr=SR, hop_length=CONFIG.hop_length)
    actual = pcen(torch.as_tensor(mel), PreprocessingConfig(frontend="pcen")).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


def test_pcen_frontend_scales_magnitudes_as_librosa_recommends() -> None:
    signal = noise()
    expected = librosa.pcen(librosa_mel(signal, 1.0) * 2**31, sr=SR, hop_length=CONFIG.hop_length)
    actual = extract(signal, config=PreprocessingConfig(frontend="pcen"))[0, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3)


# --- Signals with a known answer ---


@pytest.mark.parametrize("freq", [1000, 2000, 4000, 8000])
def test_tone_peaks_in_the_mel_bin_of_its_frequency(freq: int) -> None:
    peaks = extract(tone(freq))[0, 0].argmax(axis=0)
    expected = np.abs(MEL_CENTRES - freq).argmin()
    assert np.abs(peaks - expected).max() <= 1  # the tone may sit between two filters


def test_rising_chirp_draws_a_rising_line() -> None:
    peaks = extract(chirp(1000, 8000))[0, 0].argmax(axis=0)
    assert (np.diff(peaks) >= 0).all()
    assert np.abs(MEL_CENTRES[peaks[2]] - 1000) < 150
    assert np.abs(MEL_CENTRES[peaks[-3]] - 8000) < 400


def test_silence_is_the_constant_floor() -> None:
    np.testing.assert_allclose(extract(np.zeros(N, dtype=np.float32)), -100.0)  # 10*log10(amin)


def test_dynamic_range_is_limited_to_top_db() -> None:
    signal = tone(1000)
    signal[N // 2 :] = 0.0
    features = extract(signal)
    assert features.max() - features.min() == pytest.approx(80.0, abs=1e-3)


def test_ten_times_the_amplitude_is_twenty_decibels() -> None:
    quiet, loud = extract(noise(0.01)), extract(noise(0.1))
    np.testing.assert_allclose(loud - quiet, 20.0, atol=1e-3)


def test_pcen_suppresses_a_steady_hum_that_logmel_keeps() -> None:
    """The point of PCEN: a constant hum fades, a short chirp on top of it stands out."""
    signal = tone(500, 0.3)
    burst = slice(3 * SR, 3 * SR + SR // 10)
    signal[burst] += tone(4000, 0.03)[burst]
    hum, bird = (int(np.abs(MEL_CENTRES - f).argmin()) for f in (500, 4000))
    logmel = extract(signal)[0, 0]
    pcen = extract(signal, config=PreprocessingConfig(frontend="pcen"))[0, 0]
    frames = slice(300, 311)
    assert logmel[hum, frames].max() > logmel[bird, frames].max()
    assert pcen[hum, frames].max() < pcen[bird, frames].max()


# --- Properties that serving relies on ---


@pytest.mark.parametrize("frontend", ["logmel", "pcen"])
def test_a_window_does_not_depend_on_its_batch(frontend: str) -> None:
    """top_db is relative to the peak: taken over the batch, a loud neighbour would clip others."""
    config = PreprocessingConfig.model_validate({"frontend": frontend})
    quiet = noise(1e-5)
    alone = extract(quiet, config=config)[0]
    np.testing.assert_allclose(extract(tone(1000, 1.0), quiet, config=config)[1], alone, rtol=1e-5)


def test_a_long_recording_gives_the_same_features_as_its_windows_one_by_one() -> None:
    signals = [tone(500.0 * (i + 1), 0.01 * (i + 1)) for i in range(19)]
    one_by_one = np.concatenate([extract(signal) for signal in signals])
    np.testing.assert_array_equal(extract(*signals), one_by_one)


def test_normalise_uses_the_statistics_from_the_config() -> None:
    config = PreprocessingConfig(subtract_peak=False).with_normalisation(mean=-40.0, std=20.0)
    features = torch.tensor([[-40.0, -20.0, -80.0]])
    assert normalise(features, config).tolist() == [[0.0, 1.0, -2.0]]


def test_a_quiet_window_and_its_louder_copy_give_the_same_model_input() -> None:
    """Loudness tells the noise datasets from the bird recordings (risk R17)."""
    config = CONFIG.with_normalisation(mean=-40.0, std=20.0)
    quiet = tone(3000, 0.01) + noise(0.0001)
    both = normalise(torch.from_numpy(extract(quiet, 8 * quiet)), config)
    assert both[0].max().item() == pytest.approx(2.0)  # the peak is 0 dB: (0 + 40) / 20
    torch.testing.assert_close(both[0], both[1], atol=1e-4, rtol=0)


def test_peak_subtraction_leaves_pcen_alone() -> None:
    """PCEN already divides every band by its own running level."""
    config = PreprocessingConfig(frontend="pcen").with_normalisation(mean=1.0, std=2.0)
    assert normalise(torch.tensor([[3.0, 5.0]]), config).tolist() == [[1.0, 2.0]]


def test_normalise_without_statistics_is_an_error() -> None:
    with pytest.raises(ValueError, match="norm_mean"):
        normalise(torch.zeros(1), CONFIG)


def test_windows_of_the_wrong_length_are_rejected() -> None:
    with pytest.raises(ValueError, match="160000"):
        FeatureExtractor(CONFIG)(np.zeros((1, 1000), dtype=np.float32))
