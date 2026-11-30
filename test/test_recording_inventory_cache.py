"""Navigation and pipeline builds must not repeatedly parse CARACAL logs."""
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.PipelineFactory import PipelineFactory
from src.RecordingInventoryCache import RecordingInventoryCache
from test_caracal_streamer_roots import streamer_type, make_session


def test_factory_shares_recording_metadata_but_not_runtime_links(streamer_type, tmp_path, monkeypatch):
    session = make_session(tmp_path, 'session')
    factory = PipelineFactory()
    definition = PipelineDefinition('Recording source', '', (
        StageDefinition('caracal_streamer', 'Source', {'rootpath': str(tmp_path)}),
    ))
    parse = Mock(side_effect=streamer_type._parse_audio_packets)
    monkeypatch.setattr(streamer_type, '_parse_audio_packets', lambda self, progress=None: parse(self, progress))
    first = factory.build(definition, metadata_only=True).head
    assert not first.syslog_files  # Hash lookup alone never discovers recordings.
    assert first.configuration_parameters()['rootpath'] == str(tmp_path)
    parse.assert_not_called()
    original = first.get_audio_packets()
    original[0].audio_paths.clear()
    original[0].misc_metadata['session_header'].sysDuration = 99
    second = factory.build(definition).head
    assert first is not second
    progress = Mock()
    packets = second.get_audio_packets(progress_callback=progress)
    assert len(packets[0].audio_paths) == 2
    assert packets[0].misc_metadata['session_header'].sysDuration == 6
    assert first.get_config_hash() == second.get_config_hash()
    assert parse.call_count == 1
    progress.assert_called_once_with((1, 1))
    # A changed log is parsed again; another factory build detects new sessions.
    with (session / 'syslog.txt').open('a') as handle:
        handle.write('changed\n')
    factory.build(definition).head.get_audio_packets()
    assert parse.call_count == 2
    make_session(tmp_path, 'second')
    assert len(factory.build(definition).head.get_audio_packets()) == 2
    assert parse.call_count == 3


def test_concurrent_inventory_requests_parse_once(tmp_path):
    log = tmp_path / 'syslog.txt'
    log.write_text('one')
    cache = RecordingInventoryCache()
    load = Mock(return_value=[{'paths': ['one']}])
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(cache.get, str(tmp_path), [str(log)], load) for _ in range(2)]
    first, second = [future.result() for future in futures]
    load.assert_called_once_with()
    assert first == second and first is not second
    first[0]['paths'].clear()
    assert second[0]['paths'] == ['one']


def test_failed_and_changed_during_load_not_cached(tmp_path):
    log = tmp_path / 'syslog.txt'
    log.write_text('one')
    cache = RecordingInventoryCache()
    def changed():
        log.write_text('longer')
        return [1]
    assert cache.get(str(tmp_path), [str(log)], changed) == [1]
    load = Mock(return_value=[2])
    assert cache.get(str(tmp_path), [str(log)], load) == [2]
    load.assert_called_once_with()
    log.write_text('another version')
    failed = Mock(side_effect=RuntimeError('cancelled'))
    with pytest.raises(RuntimeError, match='cancelled'):
        cache.get(str(tmp_path), [str(log)], failed)
    retry = Mock(return_value=[3])
    assert cache.get(str(tmp_path), [str(log)], retry) == [3]
    retry.assert_called_once_with()


def test_prepare_page_navigation_does_not_invalidate_coverage():
    source = Path(__file__).resolve().parents[1] / 'src' / 'GuidedMode.py'
    tree = ast.parse(source.read_text())
    guide = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'GuidedMode')
    method = next(node for node in guide.body if isinstance(node, ast.FunctionDef) and node.name == 'go_to')
    namespace = {'_ACTIVE_RUN': set()}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    for previous in (2, 3):
        owner = SimpleNamespace(
            pages=SimpleNamespace(count=lambda: 4, currentIndex=lambda: previous, setCurrentIndex=Mock()),
            pipeline=SimpleNamespace(model=SimpleNamespace(status='idle')),
            _coverage_now=lambda: SimpleNamespace(chunks=1), _setup_committed=lambda: True,
            _coverage_pending=False, _learning=None, _invalidate_coverage=Mock(), refresh=Mock(),
        )
        namespace['go_to'](owner, 1)
        owner._invalidate_coverage.assert_not_called()
        owner.pages.setCurrentIndex.assert_called_once_with(1)
        owner.refresh.assert_called_once_with()
