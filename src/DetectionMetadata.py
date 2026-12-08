"""Resolve optional recording metadata without audio I/O or Qt."""

from datetime import datetime, timezone

from src.CanonicalChunkGrid import CanonicalChunkGrid


class DetectionMetadata:
    """Only use packets belonging to the detection run's embedding space."""

    def __init__(self):
        self._context = None
        self._labels = {}

    @property
    def space(self):
        return self._context.space if self._context is not None else None

    @property
    def grid(self):
        return self._context.grid if self._context is not None else None

    def set_context(self, context):
        self._context = context

    def _packet(self, recording_id):
        return self._context.packets.get(recording_id) if self._context is not None else None

    def set_labels(self, labels):
        """Human labels for the currently viewed classifier (not predictions)."""
        self._labels = dict(labels)

    def snapshot(self):
        """Freeze the current context for a background sort/page/export job.

        The project can activate a different pipeline or labels can be edited
        before a query completes. Each request must use one consistent view
        of the recording lookup and human-label mapping.
        """
        copy = DetectionMetadata()
        copy._context = self._context
        copy._labels = self._labels.copy()
        return copy

    def sort_value(self, run, field, recording_id, chunk_index):
        """Return exactly the value shown in a sortable metadata column.

        The caller uses this as a per-connection SQLite ordering callback,
        so results are sorted across *all* pages without loading every
        detection into a Python list. A missing field is represented by None.
        """
        if field == "recording":
            packet = (
                self._packet(recording_id)
                if self.space == run.embedding_space else None
            )
            return (packet.display_name or recording_id) if packet else recording_id
        if field == "human_label":
            from src.EmbeddingCorpus import EmbeddingRef
            return self._labels.get(EmbeddingRef(recording_id, chunk_index), "Unlabelled")
        if field not in ("start_s", "end_s", "duration_s", "device_id", "capture_start"):
            raise ValueError(f"Unsupported metadata sort column: {field}")
        from src.Detection import Detection
        from src.EmbeddingCorpus import EmbeddingRef
        detection = Detection(run.run_id, EmbeddingRef(recording_id, chunk_index), 0.0)
        return self.resolve(run, detection)[field]

    def resolve(self, run, detection):
        """Return stable, display-friendly metadata (missing values are None)."""
        result = {
            "recording": detection.ref.recording_id,
            "recording_id": detection.ref.recording_id,
            "chunk": detection.ref.chunk_index,
            "score": detection.score,
            "human_label": self._labels.get(detection.ref, "Unlabelled"),
            "start_s": None,
            "end_s": None,
            "duration_s": None,
            "device_id": None,
            "card_id": None,
            "latitude": None,
            "longitude": None,
            "capture_start": None,
            "source_status": "Matching recording inventory unavailable",
        }
        if self.space != run.embedding_space:
            return result
        if self.grid is None:
            result["source_status"] = "Recording inventory has no active chunk grid"
            return result
        packet = self._packet(detection.ref.recording_id)
        if packet is None:
            result["source_status"] = "Recording not present in the prepared dataset"
            return result
        result["source_status"] = "Chunk unavailable in the current recording"

        result["recording"] = packet.display_name or detection.ref.recording_id
        if isinstance(self.grid, CanonicalChunkGrid):
            try:
                start, end = self.grid.chunk_bounds(
                    detection.ref.chunk_index, packet.duration
                )
                result.update(start_s=start, end_s=end, duration_s=end - start)
                result["source_status"] = "Chunk reference resolves in recording inventory"
            except (ValueError, IndexError, TypeError):
                pass

        misc = packet.misc_metadata if isinstance(packet.misc_metadata, dict) else {}
        # CARACAL metadata keys are optional. Never stringify arbitrary parsed
        # headers or large nested values into a Qt table cell.
        for target, keys in (
            ("device_id", ("device_id", "device", "Device ID")),
            ("card_id", ("card_id", "card", "Card ID")),
        ):
            for key in keys:
                value = misc.get(key)
                if isinstance(value, (str, int, float, bool)):
                    result[target] = str(value)
                    break
        result["latitude"] = packet.lat
        result["longitude"] = packet.lon
        if packet.capture_start_time is not None:
            try:
                result["capture_start"] = datetime.fromtimestamp(
                    float(packet.capture_start_time), tz=timezone.utc
                ).isoformat()
            except (OverflowError, ValueError, TypeError, OSError):
                pass
        return result
