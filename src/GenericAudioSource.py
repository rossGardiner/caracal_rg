"""Expose ordinary audio files as independent logical recordings."""

import os
from hashlib import sha256
from pathlib import Path

import soundfile as sf

from src.AudioPacket import AudioPacket
from src.AudioPacketSource import AudioPacketSource
from src.PipelineLink import PipelineLink


class GenericAudioSource(PipelineLink, AudioPacketSource):
    """Discover audio files; leave chunking and resampling to downstream links."""

    # Directory discovery avoids probing unrelated files. An explicitly selected
    # file can have any extension recognised by the bundled libsndfile.
    AUDIO_SUFFIXES = frozenset({
        '.wav', '.wave', '.wavex', '.rf64', '.w64', '.flac', '.mp3',
        '.ogg', '.oga', '.opus', '.aif', '.aiff', '.aifc', '.au', '.snd', '.caf',
    })

    def __init__(self, path: str, recursive: bool = False):
        super().__init__()
        self.path = str(path)
        self.recursive = bool(recursive)
        self._workload_callback = None

    def configuration_parameters(self):
        return {'path': self.path, 'recursive': self.recursive}

    def _files(self):
        if not self.path.strip():
            raise ValueError('Audio file or directory is empty')
        root = Path(self.path).expanduser().resolve(strict=True)
        if root.is_file():
            return root.parent, [root]
        if not root.is_dir():
            raise ValueError(f'Not an audio file or directory: {root}')
        candidates = root.rglob('*') if self.recursive else root.iterdir()
        files = sorted(
            p for p in candidates
            if p.suffix.lower() in self.AUDIO_SUFFIXES and p.is_file()
        )
        if not files:
            raise ValueError(f'No supported audio files found in {root}')
        return root, files

    def get_audio_packets(self, progress_callback=None, *, refresh=False):
        root, files = self._files()
        packets = []
        seen = set()
        for index, path in enumerate(files, start=1):
            resolved = path.resolve(strict=True)
            # A deterministic, path-based identity consistent across runs and
            # file/folder selection. Do not collide with CARACAL recording IDs.
            key = os.path.normcase(str(resolved))
            if key not in seen:
                info = sf.info(str(resolved))
                if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                    raise ValueError(f'Empty or invalid audio: {path}')
                packets.append(AudioPacket(
                    audio_paths=[str(resolved)],
                    duration=info.frames / info.samplerate,
                    recording_id=sha256(('generic-audio\0' + key).encode('utf-8')).hexdigest(),
                    display_name=path.relative_to(root).as_posix(),
                    misc_metadata={
                        'source': 'generic_audio',
                        'sample_rate': int(info.samplerate),
                        'source_channels': int(info.channels),
                        'audio_format': info.format,
                    },
                ))
                seen.add(key)
            if progress_callback is not None:
                progress_callback((index, len(files)))
        return packets

    def set_workload_callback(self, callback):
        self._workload_callback = callback

    def stream(self, packets=None):
        if packets is None:
            packets = self.get_audio_packets()
        if self._workload_callback is not None:
            self._workload_callback(sum(p.duration for p in packets), len(packets))
        for packet in packets:
            self.next_audio(packet)
