"""Read-only recording lookup shared by review and detections, independent of Qt."""
from types import MappingProxyType

from src.AudioReader import AudioReader
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.QuickReviewAudio import load_review_chunk


class RecordingContext:
    """One prepared dataset and canonical grid; never owns embedding vectors."""

    def __init__(self, space, packets, grid, *, is_caracal, signature=None):
        self.space = space
        self.signature = signature
        self.grid = grid
        self.is_caracal = is_caracal
        self.packets = MappingProxyType({str(packet.recording_id): packet
                                        for packet in packets if packet.recording_id is not None})

    @classmethod
    def from_pipeline(cls, loader, creator, packets, *, signature=None):
        space = EmbeddingSpaceKey(creator.get_config_hash(), creator.embedding_name)
        return cls(space, packets, loader.chunk_grid, is_caracal=loader.is_caracal, signature=signature)

    def load_chunk(self, ref):
        packet = self.packets.get(ref.recording_id)
        if packet is None:
            raise ValueError("This recording is not present in the prepared dataset.")
        if packet.audio_content_id is not None:
            from src.AudioContentIdentity import verify_recording
            verify_recording(packet)
        return load_review_chunk(ref=ref, packet=packet, chunk_grid=self.grid,
                                 audio_reader=AudioReader(is_caracal=self.is_caracal))
