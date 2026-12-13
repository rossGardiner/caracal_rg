"""Resolve optional recording metadata without audio I/O or Qt."""

from datetime import datetime, timezone

from src.CanonicalChunkGrid import CanonicalChunkGrid


class DetectionMetadata:
    """Only use packets belonging to the detection run's embedding space."""

    def __init__(self):
        self._context = None
        from src.Partitions import PartitionCatalog
        self._partitions = PartitionCatalog()
        self._membership = {}

    @property
    def space(self):
        return self._context.space if self._context is not None else None

    @property
    def grid(self):
        return self._context.grid if self._context is not None else None

    def set_context(self, context):
        self._context = context
        self._refresh_partitions()

    def set_partitions(self, catalog):
        self._partitions = catalog
        self._refresh_partitions()

    def _refresh_partitions(self):
        try:
            self._membership = self._partitions.membership(self._context)
        except ValueError:
            self._membership = self._partitions.original_membership()
        self._partition_names = {p.number: p.name for p in self._partitions.partitions}

    def _packet(self, recording_id):
        return self._context.packets.get(recording_id) if self._context is not None else None

    def snapshot(self):
        """Capture the recording context for a background sort/page/export."""
        copy = DetectionMetadata()
        copy._context = self._context
        copy._partitions = self._partitions
        copy._membership = self._membership
        copy._partition_names = getattr(self, "_partition_names", {})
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
        if field not in ("start_s", "end_s", "duration_s", "device_id", "capture_start",
                         "location", "latitude", "longitude", "partition_id", "partition_name"):
            raise ValueError(f"Unsupported metadata sort column: {field}")
        from src.Detection import Detection
        from src.EmbeddingCorpus import EmbeddingRef
        detection = Detection(run.run_id, EmbeddingRef(recording_id, chunk_index), 0.0)
        return self.resolve(run, detection)[field]

    def resolve(self, run, detection):
        """Return stable, display-friendly metadata (missing values are None)."""
        result = self.resolve_ref(run.embedding_space, detection.ref)
        result.update(score=detection.score, verification=detection.verification)
        return result

    def resolve_ref(self, space, ref):
        """Shared chunk metadata for detection and partition browsers."""
        partition_id = self._membership.get(ref, 0) if self._partitions.space == space else (0 if not self._partitions.partitions else None)
        names = getattr(self, "_partition_names", {})
        if isinstance(partition_id, tuple):
            name = ', '.join(names[n] for n in partition_id)
            partition_id = ', '.join(map(str, partition_id))
        else:
            name = names.get(partition_id, "Main" if partition_id == 0 else None)
        result = {
            "partition_id": partition_id,
            "partition_name": name,
            "recording": ref.recording_id,
            "recording_id": ref.recording_id,
            "chunk": ref.chunk_index,
            "location": None,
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
        if self.space != space:
            return result
        if self.grid is None:
            result["source_status"] = "Recording inventory has no active chunk grid"
            return result
        packet = self._packet(ref.recording_id)
        if packet is None:
            result["source_status"] = "Recording not present in the prepared dataset"
            return result
        result["source_status"] = "Chunk unavailable in the current recording"

        result["recording"] = packet.display_name or ref.recording_id
        if isinstance(self.grid, CanonicalChunkGrid):
            try:
                start, end = self.grid.chunk_bounds(
                    ref.chunk_index, packet.duration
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
            ("location", ("location", "site", "site_name")),
        ):
            for key in keys:
                value = misc.get(key)
                if isinstance(value, (str, int, float, bool)):
                    result[target] = str(value)
                    break
        # Unknown/non-finite GPS coordinates stay blank, not invented sites.
        from math import isfinite
        for field, value, limit in (("latitude", packet.lat, 90), ("longitude", packet.lon, 180)):
            try:
                coordinate = float(value)
                if isfinite(coordinate) and abs(coordinate) <= limit:
                    result[field] = coordinate
            except (TypeError, ValueError):
                pass
        if packet.capture_start_time is not None:
            try:
                result["capture_start"] = datetime.fromtimestamp(
                    float(packet.capture_start_time), tz=timezone.utc
                ).isoformat()
            except (OverflowError, ValueError, TypeError, OSError):
                pass
        return result
