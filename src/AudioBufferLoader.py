# AudioBufferLoader
# A pipeline link which takes an AudioPacket and produces AudioBuffers
# which reference that packet. Buffer sizes can be configured appropriately.
#
# Treats the ordered WAV files referenced by an AudioPacket as one continuous
# logical audio stream. It loads audio into fixed-size, non-overlapping buffers
# and carries any partially filled buffer across file boundaries, taking the
# remaining samples from the beginning of the next WAV.
#
# Per-file read positions are tracked independently, while the accumulated
# buffer contents and emitted sample offset persist across files.
# The final buffer may be shorter than the configured size and is emitted
# without padding.

import sys
from bisect import bisect_right

from src.AudioPacket import AudioPacket
from src.AudioBuffer import AudioBuffer
from src.AudioReader import AudioReader
from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.PipelineLink import PipelineLink


class AudioBufferLoader(PipelineLink):
    """
    Pipeline link that loads fixed-size AudioBuffer objects from audio files.

    Treats the list of WAV files in an AudioPacket as a continuous logical
    stream and emits non-overlapping AudioBuffers of a configured duration.

    Partially-filled buffers at file boundaries are carried forward across
    files; the final buffer may be shorter than the configured size.
    """

    def __init__(
        self,
        chunk_grid: CanonicalChunkGrid,
        is_caracal: bool = True,
    ):
        """
        Create an AudioBufferLoader.

        Args:
            chunk_grid:
                Shared canonical chunk grid used by both batch processing
                and interactive browsing.

            is_caracal:
                If True, attempt to use caracal.DataGetter where available.
        """

        super().__init__()

        if not isinstance(
            chunk_grid,
            CanonicalChunkGrid,
        ):
            raise TypeError(
                "chunk_grid must be a CanonicalChunkGrid"
            )

        self.chunk_grid = chunk_grid
        self.is_caracal = is_caracal

        self.incremental_work = None  # Optional runtime-only computation policy.
        self.reader = AudioReader(
            is_caracal=is_caracal
        )

    # ======================================================
    # Configuration
    # ======================================================

    def configuration_parameters(
        self,
    ) -> dict[str, any]:
        """
        Return configuration parameters affecting emitted AudioBuffers.
        """

        # Keep the existing "buffer_seconds" key so this refactor does
        # not change the pipeline hash or invalidate compatible caches.
        return {
            "buffer_seconds": self.chunk_grid.chunk_duration_s,
            "is_caracal": self.is_caracal,
        }

    # ======================================================
    # Pipeline input
    # ======================================================

    def next_audio(
        self,
        packet: AudioPacket,
    ) -> None:
        """
        Convert an AudioPacket into one or more AudioBuffers.

        Args:
            packet:
                Packet describing audio files and offsets.
        """

        if not isinstance(
            packet,
            AudioPacket,
        ):
            raise TypeError(
                "AudioBufferLoader expects an AudioPacket"
            )

        if self.callback is None:
            return

        self.load_buffers(
            packet
        )

    # ======================================================
    # Buffer loading
    # ======================================================

    def load_buffers(self, packet: AudioPacket) -> None:
        """
        Emit canonical fixed-size AudioBuffers from an AudioPacket.

        AudioBufferLoader owns chunking.

        AudioReader owns physical audio access.
        """

        self.reader.timings = self.timings
        with self.reader.read_ahead(packet) as prefetch:
            self._load_buffers(packet, prefetch)

    def _load_buffers(self, packet: AudioPacket, prefetch: bool) -> None:
        if not packet.audio_paths:
            raise ValueError(
                f"AudioPacket {packet.id} has no audio paths"
            )

        if packet.offset < 0:
            raise ValueError(
                f"AudioPacket {packet.id} offset cannot be negative"
            )

        if (
            packet.duration is not None
            and packet.duration <= 0
        ):
            raise ValueError(
                f"AudioPacket {packet.id} duration must be positive"
            )

        # ======================================================
        # Logical recording information
        # ======================================================

        try:
            # Validate the recording once before opening its headers. The
            # reader verifies individual physical reads against this snapshot.
            if packet.audio_content_id is not None:
                from src.AudioContentIdentity import verify_recording
                verify_recording(packet)
            (
                sample_rate,
                total_samples,
            ) = self.reader.get_info(
                packet
            )
        except FileNotFoundError as exc:
            # AudioReader checks WAV metadata as part of opening this
            # recording. Skip the complete packet, without emitting any
            # buffers or making an extra discovery-time filesystem pass.
            self._warn_missing_audio(packet, exc)
            return

        buffer_samples = max(
            1,
            round(
                self.chunk_grid.chunk_duration_s
                * sample_rate
            ),
        )

        # ======================================================
        # Packet start
        # ======================================================

        start_sample = round(
            packet.offset
            * sample_rate
        )

        if start_sample > total_samples:
            raise ValueError(
                f"AudioPacket {packet.id} offset lies beyond "
                "the available audio"
            )

        #
        # Starting exactly at EOF simply produces no buffers.
        #
        if start_sample == total_samples:
            return

        # ======================================================
        # Canonical chunk index
        # ======================================================

        try:
            chunk_index = (
                self.chunk_grid.aligned_chunk_index(
                    packet.offset
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"AudioPacket {packet.id} offset "
                f"{packet.offset}s is not aligned to "
                f"the {self.chunk_grid.chunk_duration_s}s "
                "canonical chunk grid"
            ) from exc

        # ======================================================
        # Number of samples requested by this packet
        # ======================================================

        available_samples = (
            total_samples
            - start_sample
        )

        if packet.duration is None:

            requested_samples = (
                available_samples
            )

        else:

            requested_samples = min(
                round(
                    packet.duration
                    * sample_rate
                ),
                available_samples,
            )

        # ======================================================
        # Emit canonical buffers
        # ======================================================

        emitted_samples = 0
        work = self.incremental_work
        work_end = requested_samples
        if work is not None:
            emitted_samples, chunk_index, work_end = work.begin(
                packet, buffer_samples, requested_samples, chunk_index
            )

        # Compute physical read-ahead targets once per file, not per chunk.
        # The loader owns chunk selection; the reader owns the single WAV slot.
        file_ends = self.reader.get_metadata(packet).file_end_samples if prefetch else ()
        last_prefetch_boundary = -1

        while (
            emitted_samples
            < work_end
        ):

            if work is not None:
                work.check()
            samples_remaining = (
                work_end
                - emitted_samples
            )

            samples_to_read = min(
                buffer_samples,
                samples_remaining,
            )

            # Cached chunks must be skipped before any waveform read.
            if work is not None and work.is_cached(chunk_index):
                emitted_samples += samples_to_read
                chunk_index += 1
                continue

            try:
                with self.measure_stage('audio_read'):
                    waveform, read_sample_rate = (
                        self.reader.read_samples(
                            packet=packet,
                            start_sample=(
                                start_sample
                                + emitted_samples
                            ),
                            sample_count=samples_to_read,
                        )
                    )
            except FileNotFoundError as exc:
                # A file may disappear after the metadata check. We cannot
                # retract buffers already sent downstream, so make that
                # distinction explicit in the warning.
                self._warn_missing_audio(
                    packet, exc, partial=bool(emitted_samples)
                )
                return

            if (
                read_sample_rate
                != sample_rate
            ):
                raise ValueError(
                    "AudioReader returned an unexpected "
                    "sample rate"
                )

            valid_samples = len(
                waveform
            )

            if valid_samples == 0:
                break

            audio_buffer = AudioBuffer(
                packet=packet,
                waveform=waveform,
                sample_rate=sample_rate,

                #
                # Keep the existing packet-relative offset
                # semantics for this commit.
                #
                start_offset_s=(
                    emitted_samples
                    / sample_rate
                ),

                valid_samples=(
                    valid_samples
                ),

                left_context_samples=0,
                right_context_samples=0,

                chunk_index=chunk_index,
            )

            if file_ends:
                absolute_start = start_sample + emitted_samples
                # Last file touched by this actual (possibly straddling) chunk.
                last_file = bisect_right(file_ends, absolute_start + valid_samples - 1)
                if last_file != last_prefetch_boundary:
                    last_prefetch_boundary = last_file
                    self._prefetch_next_file(
                        packet, file_ends, last_file, absolute_start,
                        start_sample + work_end, buffer_samples, chunk_index, work,
                    )

            if work is None:
                self.callback.next_audio(audio_buffer)
            else:
                work.process(audio_buffer)

            if self.timings is not None:
                self.timings.report()

            emitted_samples += (
                valid_samples
            )

            chunk_index += 1

            #
            # A short read means the physical recording ended.
            #
            if (
                valid_samples
                < samples_to_read
            ):
                break
    

    def _prefetch_next_file(self, packet, file_ends, last_file, current_start,
                            stop_sample, buffer_samples, chunk_index, work):
        """Find the next physical file containing any required future chunk."""
        if last_file + 1 >= len(file_ends):
            return
        # First future chunk touching audio beyond the current physical file.
        # It may begin in the current file and cross the boundary.
        delta = max(1, (file_ends[last_file] - current_start) // buffer_samples)
        candidate = current_start + delta * buffer_samples
        while candidate < stop_sample:
            if work is None or not work.is_cached(chunk_index + delta):
                target = max(last_file + 1, bisect_right(file_ends, candidate))
                # Skip zero-length files as the range reader does.
                while target < len(file_ends) and file_ends[target] == file_ends[target - 1]:
                    target += 1
                if target < len(file_ends) and file_ends[target - 1] < min(
                        stop_sample, candidate + buffer_samples):
                    self.reader.prefetch_file(packet, target)
                return
            delta += 1
            candidate += buffer_samples
            if work is not None and delta % 256 == 0:
                work.check()

    @staticmethod
    def _warn_missing_audio(
        packet: AudioPacket, error: FileNotFoundError, partial: bool = False
    ) -> None:
        """Report a missing WAV once, without suppressing other reader errors."""
        syslog = packet.misc_metadata.get("syslog_file")
        source = f" (syslog: {syslog})" if syslog else ""
        note = (
            " Some buffers were already emitted before the file disappeared."
            if partial else ""
        )
        print(
            f"WARNING: Skipping {'remainder of ' if partial else ''}recording "
            f"{packet.recording_id or packet.id}{source}: "
            f"audio file missing: {error}.{note}",
            file=sys.stderr,
        )
