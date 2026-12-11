from dataclasses import replace

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.PipelineLink import PipelineLink
from src.AudioBuffer import AudioBuffer


class HighPassFilter(PipelineLink):
    """Independent, zero-phase Butterworth high-pass filtering per chunk."""
    CONFIG_VERSION = 2

    def __init__(
        self,
        cutoff_hz: float = 60.0,
        order: int = 4,
    ) -> None:
        """Create a HighPassFilter.

        Args:
            cutoff_hz (float): Cutoff frequency in Hz; must be > 0 and below Nyquist.
            order (int): Filter order; must be > 0.
        """
        super().__init__()

        if cutoff_hz <= 0:
            raise ValueError(
                "cutoff_hz must be greater than zero"
            )

        if order <= 0:
            raise ValueError(
                "order must be greater than zero"
            )

        self.cutoff_hz = float(cutoff_hz)
        self.order = int(order)

        self._sos_by_rate = {}

    def configuration_parameters(self) -> dict[str, any]:
        return {
            "order": self.order,
            "cutoff_hz": self.cutoff_hz
        }

    def next_audio(self, audio: AudioBuffer) -> None:
        with self.measure_stage('high_pass'):
            filtered_buffer = self.process(audio)

        if self.callback is not None:
            self.callback.next_audio(
                filtered_buffer
            )

    def process(
        self,
        audio: AudioBuffer,
    ) -> AudioBuffer:
        """Filter one AudioBuffer and return the processed buffer.

        next_audio() delegates to this method so batch processing and
        interactive processing use the same filtering implementation.
        """

        if not isinstance(audio, AudioBuffer):
            raise TypeError(
                "HighPassFilter expects an AudioBuffer"
            )

        if audio.waveform.size == 0:
            raise ValueError(
                "Cannot filter an empty AudioBuffer"
            )

        waveform = np.asarray(
            audio.waveform,
            dtype=np.float32,
        )

        # Standardise mono audio to shape (samples, channels).
        if waveform.ndim == 1:
            waveform = waveform[:, np.newaxis]

        if waveform.ndim != 2:
            raise ValueError(
                "AudioBuffer waveform must have shape "
                "(samples,) or (samples, channels)"
            )

        rate = audio.sample_rate
        if self.cutoff_hz >= rate / 2:
            raise ValueError('High-pass cutoff must be below Nyquist')
        if rate not in self._sos_by_rate:
            self._sos_by_rate[rate] = butter(self.order, self.cutoff_hz,
                btype='highpass', fs=rate, output='sos')
        sos = self._sos_by_rate[rate]
        # Match SciPy's default padding for normal chunks, and explicitly
        # limit it for short final chunks (including a single sample).
        default = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(),
                                                (sos[:, 5] == 0).sum()))
        filtered = sosfiltfilt(sos, waveform, axis=0, padtype='odd',
                               padlen=min(int(default), len(waveform) - 1))
        return replace(audio, waveform=filtered.astype(np.float32, copy=False))
