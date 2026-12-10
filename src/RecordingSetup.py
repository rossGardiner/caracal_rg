"""Read-only setup preflight; no widgets, pipeline construction or inference."""

from dataclasses import dataclass
from pathlib import Path

from src.PipelineDefinitions import DEFAULT_MODEL_PATH
from src.ResourcePaths import resource_path


@dataclass(frozen=True)
class SetupCheck:
    root: str
    model: str
    folder_accessible: bool = False
    session_count: int = 0
    missing_count: int = 0
    model_exists: bool = False

    @property
    def ready(self):
        return self.folder_accessible and self.session_count > 0 and self.model_exists


def check_setup(root: str, model: str) -> SetupCheck:
    # Import here so discovery happens only in the worker.
    from src.CaracalStreamer import CaracalStreamer

    accessible = False
    sessions = missing = 0
    if root:
        try:
            syslogs, missing_folders = CaracalStreamer.discover_syslogs(root)
            sessions, missing = len(syslogs), len(missing_folders)
            accessible = True
        except (OSError, ValueError, RuntimeError):
            pass

    model_exists = False
    if model:
        try:
            path = (resource_path(DEFAULT_MODEL_PATH)
                    if model.replace("\\", "/") == DEFAULT_MODEL_PATH
                    else Path(model).expanduser())
            model_exists = path.is_file()
        except (OSError, ValueError, RuntimeError):
            pass
    return SetupCheck(root, model, accessible, sessions, missing, model_exists)
