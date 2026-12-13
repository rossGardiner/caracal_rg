"""Read-only setup discovery; no widgets, embedding reads or inference."""
from dataclasses import dataclass, field
from pathlib import Path

from src.PipelineDefinitions import DEFAULT_MODEL_PATH
from src.ResourcePaths import resource_path
from src.RecordingInspection import InventoryInspection, inspect_packets


@dataclass(frozen=True)
class SetupCheck:
    root: str
    model: str
    folder_accessible: bool = False
    session_count: int = 0
    missing_count: int = 0
    model_exists: bool = False
    source_kind: str = 'caracal_streamer'
    packets: tuple = field(default_factory=tuple, repr=False, compare=False)
    inspection: InventoryInspection = field(default_factory=InventoryInspection)
    error: str = ''

    @property
    def ready(self):
        return self.folder_accessible and self.session_count > 0 and self.model_exists and not self.error


def check_setup(root: str, model: str, *, source_kind='caracal_streamer', recursive=False,
                inventory_cache=None, reporter=None, check=lambda: None, refresh=False) -> SetupCheck:
    accessible = False
    missing = 0
    packets = ()
    error = ''
    if root:
        try:
            check()
            if source_kind == 'caracal_streamer':
                from src.CaracalStreamer import CaracalStreamer
                from src.RecordingInventoryCache import RecordingInventoryCache
                path = str(resource_path(root)) if root.replace('\\', '/') == 'assets/dummy_data' else root
                source = CaracalStreamer(path, inventory_cache=inventory_cache or RecordingInventoryCache(),
                                          defer_discovery=True)
                source.register_syslog_files(allow_empty=True)
                syslogs = source.syslog_files
                accessible = True
                missing = len(source.missing_syslogs)
            elif source_kind == 'generic_audio_source':
                from src.GenericAudioSource import GenericAudioSource
                source = GenericAudioSource(root, recursive=recursive)
                accessible = Path(root).expanduser().exists()
                syslogs = None
            else:
                raise ValueError('Unsupported recording source')
            if syslogs != []:
                def progress(counts):
                    check()
                    if reporter is not None:
                        reporter.update('Discovering recordings', *counts)
                if source_kind == 'caracal_streamer':
                    packets = tuple(source.read_discovered_packets(progress, refresh=refresh))
                else:
                    packets = tuple(source.get_audio_packets(progress_callback=progress))
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            error = str(exc)
    model_exists = False
    if model:
        try:
            path = (resource_path(DEFAULT_MODEL_PATH)
                    if model.replace('\\', '/') == DEFAULT_MODEL_PATH else Path(model).expanduser())
            model_exists = path.is_file()
        except (OSError, ValueError, RuntimeError):
            pass
    return SetupCheck(root, model, accessible, len(packets), missing, model_exists,
                      source_kind, packets, inspect_packets(packets, check=check), error)
