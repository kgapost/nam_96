"""
Tests for hi-res (e.g. 96 kHz) capture support: nam.train.hires and friends.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nam.data import np_to_wav, wav_to_np
from nam.train import aliasing, core, full, hires


class TestDataInfoScaled(object):
    def test_scaled_doubles_everything(self):
        info = core._V3_DATA_INFO
        scaled = info.scaled(2)
        assert scaled.rate == 2 * info.rate
        assert scaled.t_blips == 2 * info.t_blips
        assert scaled.first_blips_start == 2 * info.first_blips_start
        assert scaled.t_validate == 2 * info.t_validate
        assert scaled.train_start == 2 * info.train_start
        assert scaled.validation_start == 2 * info.validation_start
        assert scaled.noise_interval == tuple(2 * i for i in info.noise_interval)
        assert scaled.blip_locations == (
            tuple(2 * i for i in info.blip_locations[0]),
        )

    @pytest.mark.parametrize("factor", (0, 1.5, -2))
    def test_invalid_factor(self, factor):
        with pytest.raises(ValueError):
            core._V3_DATA_INFO.scaled(factor)


@pytest.mark.parametrize(
    "rate,expected", ((48_000, 1), (96_000, 2), (192_000, 4), (96_000.0, 2))
)
def test_rate_factor(rate, expected):
    assert hires.rate_factor(rate) == expected


@pytest.mark.parametrize("rate", (44_100, 88_200, 24_000))
def test_rate_factor_invalid(rate):
    with pytest.raises(hires.HiResError):
        hires.rate_factor(rate)


class TestUpsamplePreservingSilence(object):
    def _signal(self):
        rng = np.random.default_rng(0)
        x = np.zeros(48_000 * 3)
        x[24_000:48_000] = 0.3 * rng.standard_normal(24_000)  # 0.5 s - 1.0 s
        x[72_000] = 0.5  # Isolated blip at 1.5 s
        return x

    def test_silence_is_exact(self):
        x = self._signal()
        y = hires.upsample_preserving_silence(x, 2)
        # 1.0 s + guard ... 1.5 s - guard is exactly zero
        assert np.all(y[(48_000 + 2_000) * 2 : (72_000 - 2_000) * 2] == 0.0)
        # So is the lead-in, apart from the filter settling near the noise
        assert np.all(y[: (24_000 - 2_000) * 2] == 0.0)

    def test_isolated_blip_is_held(self):
        x = self._signal()
        y = hires.upsample_preserving_silence(x, 2)
        assert np.all(y[144_000:144_002] == 0.5)
        around = np.concatenate(
            [y[(72_000 - 2_000) * 2 : 144_000], y[144_002 : (72_000 + 2_000) * 2]]
        )
        assert np.all(around == 0.0)

    def test_signal_matches_plain_resampling(self):
        from nam.models.base import resample_audio

        x = self._signal()
        y = hires.upsample_preserving_silence(x, 2)
        y_plain = resample_audio(
            x, 48_000, 96_000, passband_fraction=0.95, stopband_attenuation_db=120.0
        )
        middle = slice(26_000 * 2, 46_000 * 2)
        assert np.array_equal(y[middle], y_plain[middle])


class TestMakeInput(object):
    def test_refuses_unknown_input(self, tmp_path):
        src = tmp_path / "in.wav"
        np_to_wav(0.1 * np.random.randn(48_000), src, rate=48_000)
        with pytest.raises(hires.HiResError):
            hires.make_input(src, tmp_path / "out.wav")

    def test_force(self, tmp_path):
        src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
        x = 0.1 * np.random.default_rng(1).standard_normal(48_000)
        np_to_wav(x, src, rate=48_000)
        hires.make_input(src, dst, rate=96_000, force=True)
        y, info = wav_to_np(dst, info=True)
        assert info.rate == 96_000
        assert info.sampwidth == 3
        assert len(y) == 2 * len(x)
        with open(hires._sidecar_path(dst)) as fp:
            sidecar = json.load(fp)
        assert sidecar["sample_rate"] == 96_000
        assert sidecar["factor"] == 2

    def test_refuses_48k_target_multiple(self, tmp_path):
        src = tmp_path / "in.wav"
        np_to_wav(0.1 * np.random.randn(4_800), src, rate=48_000)
        with pytest.raises(hires.HiResError):
            hires.make_input(src, tmp_path / "out.wav", rate=88_200, force=True)


def _synthetic_v3(factor: int = 2, lowpass_hz=None) -> np.ndarray:
    """
    A file with the NAM v3 layout (validation, silence, blips, training noise,
    silence, validation repeat) at 48 kHz * factor.

    :param lowpass_hz: Band-limit the noise, like real guitar DI (white noise up
        to 24 kHz overshoots when upsampled).
    """
    info = core._V3_DATA_INFO.scaled(factor)
    rate = int(info.rate)
    n = 9_120_000 * factor
    rng = np.random.default_rng(0)

    def noise(length):
        z = rng.standard_normal(length)
        if lowpass_hz is not None:
            from scipy.signal import butter, sosfilt

            z = sosfilt(butter(8, lowpass_hz, fs=rate, output="sos"), z)
            z /= np.std(z)
        return 0.15 * z

    x = np.zeros(n)
    validation = noise(info.t_validate)
    validation[: rate // 2] = 0.0  # Like the real file, it starts with silence
    x[: info.t_validate] = validation
    x[n - info.t_validate :] = validation
    for loc in info.blip_locations[0]:
        x[loc : loc + factor] = 0.99
    train_noise_start = 12 * rate
    train_noise_stop = n - info.t_validate - rate // 2
    x[train_noise_start:train_noise_stop] = noise(train_noise_stop - train_noise_start)
    return x


def _write_synthetic_v3_pair(tmp_path: Path, latency: int, factor: int = 2):
    """
    A 96 kHz synthetic v3 file, and the response of a memoryless "gear" with the
    given latency.
    """
    x = _synthetic_v3(factor)
    n, rate = len(x), 48_000 * factor
    y = np.zeros(n + rate // 5)  # Output a bit longer than the input (allowed)
    y[latency : latency + n] = 0.5 * np.tanh(2.0 * x)
    x_path, y_path = tmp_path / "input_96k.wav", tmp_path / "output_96k.wav"
    np_to_wav(x, x_path, rate=rate)
    np_to_wav(y, y_path, rate=rate)
    return x_path, y_path


class TestPrepare(object):
    def test_end_to_end(self, tmp_path):
        latency = 300
        x_path, y_path = _write_synthetic_v3_pair(tmp_path, latency)
        config_path = tmp_path / "data.json"
        config = hires.prepare(x_path, y_path, config_path)
        assert config_path.exists()
        # Calibrated latency is the true latency minus the safety margin, which is
        # 1 sample at 48 kHz = 2 samples at 96 kHz.
        assert config["common"]["delay"] == latency - 2
        assert config["train"]["ny"] == 16_384
        assert config["train"]["start_seconds"] == pytest.approx(10.0)
        assert config["train"]["stop_seconds"] == pytest.approx(-9.0)
        assert config["validation"]["start_seconds"] == pytest.approx(-9.0)
        assert config["joint"][0]["kwargs"]["level_rms_dbfs"] == -18.0

        # The config loads with the regular data pipeline
        from nam.data import Split, init_dataset

        with open(config_path) as fp:
            data_config = json.load(fp)
        data_config["common"]["nx"] = 8189
        train = init_dataset(data_config, Split.TRAIN)
        validation = init_dataset(data_config, Split.VALIDATION)
        assert train.sample_rate == 96_000
        # Last 9 s, minus what the delay compensation trims off
        assert len(validation.x) == 9 * 96_000 - config["common"]["delay"]

    def test_manual_latency_overrides(self, tmp_path):
        x_path, y_path = _write_synthetic_v3_pair(tmp_path, 300)
        config = hires.prepare(x_path, y_path, tmp_path / "d.json", latency=250)
        assert config["common"]["delay"] == 250

    def test_fails_on_changed_gear(self, tmp_path):
        """If the two validation takes differ, the replicate check fails."""
        x_path, y_path = _write_synthetic_v3_pair(tmp_path, 300)
        y, info = wav_to_np(y_path, info=True)
        y[-9 * 96_000 :] *= 0.5  # Someone turned a knob before the end
        np_to_wav(y, y_path, rate=info.rate)
        with pytest.raises(hires.HiResError):
            hires.prepare(x_path, y_path, tmp_path / "d.json")
        # ... unless told to ignore it
        hires.prepare(x_path, y_path, tmp_path / "d.json", ignore_checks=True)

    def test_rate_mismatch(self, tmp_path):
        a, b = tmp_path / "a.wav", tmp_path / "b.wav"
        np_to_wav(np.zeros(9_600), a, rate=96_000)
        np_to_wav(np.zeros(4_800), b, rate=48_000)
        with pytest.raises(hires.HiResError):
            hires.prepare(a, b, tmp_path / "d.json")


class TestExtended(object):
    """The extended input: v3 plus material for gear with long memory."""

    def test_first_extension_is_frozen(self):
        """The README's grid was trained on it; it must never change."""
        from nam.train import extended

        x, start, validation_start = extended.build(_synthetic_v3(factor=1))
        assert (len(x), start, validation_start) == (19466454, 8688000, 17739092)
        rms = np.sqrt(np.mean(x[start:validation_start] ** 2))
        assert rms == pytest.approx(0.086991847, rel=1e-6)

    def test_detailed_layout(self):
        from nam.train import extended

        v3 = _synthetic_v3(factor=1)
        x, train_start, validation_start = extended.build_detailed(v3)
        rate = extended.RATE
        assert len(x) == 600 * rate
        assert np.array_equal(x[:train_start], v3[: 181 * rate])
        assert np.array_equal(x[-9 * rate :], v3[-9 * rate :])
        # The loader needs silence before validation starts
        assert np.all(x[validation_start - rate // 2 : validation_start] == 0.0)
        assert np.abs(x[train_start : -9 * rate]).max() < 10 ** (-1 / 20) + 1e-9
        assert np.array_equal(x, extended.build_detailed(v3)[0])

    def test_extended_and_detailed_are_exclusive(self, tmp_path):
        with pytest.raises(hires.HiResError):
            hires.make_input("a.wav", tmp_path / "b.wav", extended=True, detailed=True)

    def test_build_layout(self):
        from nam.train import extended

        v3 = _synthetic_v3(factor=1)
        x, train_start, validation_start = extended.build(v3)
        split = len(v3) - 9 * 48_000
        assert train_start == split
        assert np.array_equal(x[:split], v3[:split])
        assert np.array_equal(x[-9 * 48_000 :], v3[-9 * 48_000 :])
        assert np.abs(x[split : len(x) - 9 * 48_000]).max() <= 10 ** (-1 / 20) + 1e-9
        # Silence before the extension's validation part
        assert np.all(x[validation_start - 38_400 : validation_start] == 0.0)
        # Deterministic
        assert np.array_equal(x, extended.build(v3)[0])

    def test_make_input_and_prepare(self, tmp_path):
        src, x_path = tmp_path / "v3.wav", tmp_path / "input_96k.wav"
        np_to_wav(_synthetic_v3(factor=1, lowpass_hz=8_000), src, rate=48_000)
        # The synthetic file isn't the real v3 file; pretend it is.
        hires.make_input(src, x_path, rate=96_000, force=True, extended=True)
        sidecar_path = hires._sidecar_path(x_path)
        with open(sidecar_path) as fp:
            sidecar = json.load(fp)
        sidecar["source_version"] = "3.0.0"
        with open(sidecar_path, "w") as fp:
            json.dump(sidecar, fp)
        layout = sidecar["layout"]

        latency = 300
        x = wav_to_np(x_path)
        y = np.zeros(len(x) + 9_600)
        y[latency : latency + len(x)] = 0.5 * np.tanh(2.0 * x)
        y_path = tmp_path / "output_96k.wav"
        np_to_wav(y, y_path, rate=96_000)

        config_path = tmp_path / "data.json"
        config = hires.prepare(x_path, y_path, config_path)
        validation_start = layout["extension_validation_start_seconds"]
        assert config["train"]["start_seconds"] == pytest.approx(10.0)
        assert config["train"]["stop_seconds"] == pytest.approx(validation_start)
        assert config["validation"]["start_seconds"] == pytest.approx(validation_start)

        from nam.data import Split, init_dataset

        with open(config_path) as fp:
            data_config = json.load(fp)
        data_config["common"]["nx"] = 8189
        validation = init_dataset(data_config, Split.VALIDATION)
        expected = len(x) - round(validation_start * 96_000) - config["common"]["delay"]
        assert len(validation.x) == expected


class TestAliasing(object):
    def test_linear_system_has_no_aliasing(self):
        r = aliasing.measure(
            lambda x: 0.5 * x, 48_000, fundamentals=(440.0, 3_000.0), amplitudes=(0.3,)
        )
        assert r["max_asr_db"] < -100.0

    def test_nam_file_is_measured_at_its_own_rate_by_default(self, monkeypatch):
        path = Path(__file__).parents[2] / "resources/models/identity/linear_1.nam"
        seen = []

        def fake_measure(process, model_rate, host_rate, **kwargs):
            seen.append((model_rate, host_rate))

        monkeypatch.setattr(aliasing, "measure", fake_measure)
        aliasing.measure_nam_file(path)
        aliasing.measure_nam_file(path, host_rate=96_000.0)
        assert seen[0][0] == seen[0][1]
        assert seen[1][1] == 96_000.0

    def test_oversampling_reduces_aliasing_of_a_clipper(self):
        """
        The same hard clipper aliases much less when run at 96 kHz and heard at
        48 kHz than when run at 48 kHz.
        """

        def clipper(x):
            return np.clip(4.0 * x, -1.0, 1.0)

        kwargs = dict(fundamentals=(2_000.0, 4_000.0), amplitudes=(0.5,))
        at_48k = aliasing.measure(clipper, 48_000, **kwargs)
        at_96k = aliasing.measure(clipper, 96_000, **kwargs)
        assert at_96k["mean_asr_db"] < at_48k["mean_asr_db"] - 6.0

    def test_settle_time_covers_a_long_receptive_field(self):
        """
        A linear system with a 683 ms memory doesn't alias, but the tone's onset
        does land in the analyzed segment if the settle time is too short. A
        settle time longer than the memory reports it as clean.
        """
        rate = 96_000
        receptive_field = round(0.683 * rate)
        kwargs = dict(fundamentals=(440.0,), amplitudes=(0.3,))

        def slow_linear(x):
            # Still linear, but it takes `receptive_field` samples to settle.
            kernel = np.exp(-4.0 * np.arange(receptive_field) / receptive_field)
            kernel /= kernel.sum()
            return np.convolve(x, kernel)[: len(x)]

        too_short = aliasing.measure(slow_linear, rate, settle_seconds=0.5, **kwargs)
        long_enough = aliasing.measure(
            slow_linear, rate, settle_seconds=0.683 + 0.1, **kwargs
        )
        assert too_short["max_asr_db"] > -40.0
        assert long_enough["max_asr_db"] < -100.0

    def test_settle_seconds_for_uses_the_receptive_field(self):
        class _Model:
            receptive_field = 65_533

        assert aliasing.settle_seconds_for(_Model(), 96_000.0) == pytest.approx(
            65_533 / 96_000.0 + 0.1
        )
        # Never shorter than the old fixed default
        assert aliasing.settle_seconds_for(_Model(), 192_000.0) == pytest.approx(0.5)

    def test_max_frequency_ignores_aliases_no_one_hears(self):
        """
        An alias placed above `max_frequency` is counted without the option and
        ignored with it.
        """
        rate = 48_000
        n_fft = 1 << 15
        k, f0 = aliasing._bin_centered_frequency(1_000.0, rate, n_fft)
        k_hi = int(23_000 * n_fft / rate)
        t = np.arange(n_fft) / rate
        y = np.sin(2.0 * np.pi * k * rate / n_fft * t) + 0.01 * np.sin(
            2.0 * np.pi * k_hi * rate / n_fft * t
        )
        counted = aliasing.asr_db(y, k, n_fft)
        ignored = aliasing.asr_db(
            y, k, n_fft, exclude_bins_above=int(20_000 * n_fft / rate)
        )
        assert counted["asr_db"] > -45.0
        assert ignored["asr_db"] < -100.0


class TestConvert(object):
    @staticmethod
    def _export_wavenet(tmp_path, channels=4, num_layers=4, head=None):
        from nam.models.factory import init as init_model

        dilations = [2**i for i in range(num_layers)]
        half = channels // 2
        config = {
            "layers_configs": [
                {
                    "condition_size": 1,
                    "input_size": 1,
                    "channels": channels,
                    "head": {"out_channels": half, "kernel_size": 1, "bias": False},
                    "kernel_size": 3,
                    "dilations": dilations,
                    "activation": "Tanh",
                },
                {
                    "condition_size": 1,
                    "input_size": channels,
                    "channels": half,
                    "head": {"out_channels": 1, "kernel_size": 1, "bias": True},
                    "kernel_size": 3,
                    "dilations": dilations,
                    "activation": "Tanh",
                },
            ],
            "head_scale": 0.02,
        }
        net = init_model(name="WaveNet", kwargs={"config": config})
        net.sample_rate = 48_000.0
        # Random weights, so the test isn't passed by a near-zero model
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(0.3 * torch.randn_like(p))
        net.export(tmp_path, basename="model")
        return tmp_path / "model.nam"

    @staticmethod
    def _load(path):
        from nam.models._from_nam import init_from_nam

        with open(path, "r") as fp:
            model = init_from_nam(json.load(fp))
        model.eval()
        return model

    def test_converted_model_matches_on_every_other_sample(self, tmp_path):
        """
        With all dilations doubled, output sample 2m depends only on the even
        input samples, so the converted model reproduces the 48 kHz model
        exactly on those samples, whatever the odd samples hold.
        """
        torch.manual_seed(0)
        source = self._export_wavenet(tmp_path)
        destination = tmp_path / "model_96k.nam"
        hires.convert(source, destination, factor=2)

        model48 = self._load(source)
        model96 = self._load(destination)
        assert model96.sample_rate == 96_000.0
        assert model96.receptive_field == 2 * model48.receptive_field - 1

        n_out = 64
        x48 = 0.5 * torch.randn(n_out + model48.receptive_field - 1)
        x96 = 0.5 * torch.randn(2 * len(x48))  # odd samples: unrelated noise
        x96[::2] = x48
        with torch.no_grad():
            y48 = model48(x48, pad_start=False)
            y96 = model96(x96, pad_start=False)
        assert len(y48) == n_out
        assert len(y96) == 2 * n_out
        assert torch.allclose(y96[::2], y48, atol=1e-6)

    def test_factor_four(self, tmp_path):
        torch.manual_seed(0)
        source = self._export_wavenet(tmp_path)
        destination = tmp_path / "model_192k.nam"
        converted = hires.convert(source, destination, factor=4)
        assert converted["sample_rate"] == 192_000.0
        for layer in converted["config"]["layers"]:
            assert layer["dilations"] == [4, 8, 16, 32]

    def test_refuses_to_overwrite(self, tmp_path):
        source = self._export_wavenet(tmp_path)
        destination = tmp_path / "model_96k.nam"
        hires.convert(source, destination, factor=2)
        with pytest.raises(hires.HiResError):
            hires.convert(source, destination, factor=2)
        hires.convert(source, destination, factor=2, force=True)

    def test_refuses_bad_factor(self, tmp_path):
        source = self._export_wavenet(tmp_path)
        with pytest.raises(hires.HiResError):
            hires.convert(source, destination=tmp_path / "out.nam", factor=0)

    def test_refuses_other_architectures(self, tmp_path):
        path = tmp_path / "lstm.nam"
        with open(path, "w") as fp:
            json.dump({"architecture": "LSTM", "config": {}}, fp)
        with pytest.raises(hires.HiResError):
            hires.convert(path, tmp_path / "out.nam", factor=2)

    def test_refuses_head_with_memory(self):
        config = {
            "layers": [{"dilations": [1, 2], "head": {"kernel_size": 3}}],
            "head": None,
        }
        with pytest.raises(hires.HiResError):
            hires.convert_config(config, 2)

    def test_refuses_condition_dsp(self):
        config = {
            "layers": [{"dilations": [1, 2]}],
            "condition_dsp": {"name": "WaveNet", "config": {}},
        }
        with pytest.raises(hires.HiResError):
            hires.convert_config(config, 2)


def test_nam_full_trains_and_exports_at_96k(tmp_path):
    """
    nam-full end to end on a tiny 96 kHz dataset: the export says 96000 and has
    finite loudness metadata.
    """
    # Segments must be longer than half the largest MRSTFT FFT, which is 4096
    # samples at 96 kHz.
    n = 30_000
    x = np.random.default_rng(0).uniform(-0.5, 0.5, n)
    x_path, y_path = tmp_path / "x.wav", tmp_path / "y.wav"
    np_to_wav(x, x_path, rate=96_000)
    np_to_wav(0.5 * np.tanh(2.0 * x), y_path, rate=96_000)
    data_config = {
        "train": {"start_samples": None, "stop_samples": -8_000, "ny": 4_096},
        "validation": {"start_samples": -8_000, "stop_samples": None, "ny": None},
        "common": {
            "x_path": str(x_path),
            "y_path": str(y_path),
            "delay": 0,
            "require_input_pre_silence": None,
        },
    }
    model_config = {
        "net": {
            "name": "WaveNet",
            "config": {
                "layers_configs": [
                    {
                        "condition_size": 1,
                        "input_size": 1,
                        "channels": 2,
                        "head": {"out_channels": 1, "kernel_size": 1, "bias": True},
                        "kernel_size": 3,
                        "dilations": [1, 2, 4],
                        "activation": "Tanh",
                    }
                ],
                "head_scale": 0.02,
            },
        },
        "loss": {"val_loss": "esr", "mrstft_weight": 5e-4},
        "optimizer": {"lr": 0.004},
        "lr_scheduler": {"class": "ExponentialLR", "kwargs": {"gamma": 0.99}},
    }
    learning_config = {
        "train_dataloader": {"batch_size": 4, "shuffle": True, "drop_last": True},
        "val_dataloader": {},
        "trainer": {"accelerator": "cpu", "devices": 1, "max_epochs": 1},
    }
    full.main(
        data_config, model_config, learning_config, tmp_path, no_show=True,
        make_plots=False,
    )
    with open(tmp_path / "model.nam") as fp:
        exported = json.load(fp)
    assert exported["sample_rate"] == 96_000
    assert np.isfinite(exported["metadata"]["loudness"])
