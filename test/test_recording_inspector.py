"""Source selection and inventory inspection, without the native GUI runtime."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.AudioPacket import AudioPacket
from src.RecordingInspection import inspect_packets
from src.RecordingSetup import check_setup
from src.PipelineDefinitions import (DEFAULT_EMBEDDING_PIPELINE, with_recording_source,
                                     project_pipeline_from_template)
from src.PipelineFactory import PipelineFactory
from src.EmbeddingWorkPlanner import canonical_links, inventory
from src.ProcessingIdentity import processing_signature
from src.RecordingInventoryCache import RecordingInventoryCache


class InspectorTests(unittest.TestCase):
    def test_inventory_uses_packet_metadata_not_filesystem(self):
        packets = [AudioPacket(recording_id='a', audio_paths=['/not/there/a.wav', '/not/there/b.wav'],
                               duration=70, lat=51., lon=-3., capture_start_time=0,
                               misc_metadata={'device_id': 'd1', 'card_id': 'c1', 'syslog_file': '/session/syslog.txt'}),
                   AudioPacket(recording_id='b', audio_paths=['/not/there/c.wav'], duration=30,
                               lat=float('nan'), lon=0, misc_metadata={'device_id': 'd1'})]
        result = inspect_packets(packets)
        self.assertEqual(result.file_references, 3)
        self.assertEqual(result.total_duration, 100)
        self.assertEqual(result.devices, 1)
        self.assertEqual(result.with_gps, 1)
        self.assertIn('1970-01-01', result.date_range)
        self.assertEqual(result.recordings[0].paths, tuple(packets[0].audio_paths))
        self.assertIsNone(result.recordings[0].preview_id)
        self.assertEqual(inspect_packets(packets, identified=True).recordings[0].availability, 'Missing audio')

    def test_generic_file_and_folder_discovery_and_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('one.wav', 'two.wav'):
                sf.write(root / name, np.zeros(8000), 8000)
            model = root / 'test.onnx'
            model.write_bytes(b'identity-test model')
            file = check_setup(str(root / 'one.wav'), str(model), source_kind='generic_audio_source')
            folder = check_setup(str(root), str(model), source_kind='generic_audio_source')
            self.assertTrue(file.ready)
            self.assertTrue(folder.ready)
            self.assertEqual(file.session_count, 1)
            self.assertEqual(folder.session_count, 2)
            self.assertEqual(folder.inspection.total_duration, 2)
            self.assertEqual(folder.inspection.recordings[0].sample_rate, '8 kHz')
            self.assertEqual(file.packets[0].recording_id, folder.packets[0].recording_id)
            caracal = DEFAULT_EMBEDDING_PIPELINE.copy()
            caracal.stages[6].parameters['model_path'] = str(model)
            for index in (5, 7):
                caracal.stages[index].parameters['cache_directory'] = str(root / 'embeddings.sqlite3')
            generic = with_recording_source(caracal, str(root), 'generic_audio_source')
            self.assertEqual(generic.stages[0].parameters['path'], str(root))
            self.assertFalse(generic.stages[1].parameters['is_caracal'])
            self.assertTrue(caracal.stages[1].parameters['is_caracal'])
            factory = PipelineFactory()
            factory.recording_inventory_cache = RecordingInventoryCache(root / 'catalogue.sqlite3')
            self.assertNotEqual(processing_signature(caracal, factory), processing_signature(generic, factory))
            # The same existing processing pipeline can prepare either source.
            graph = factory.build(generic, metadata_only=True)
            links = canonical_links(graph)
            self.assertFalse(links[1].is_caracal)
            with patch("src.AudioContentIdentity.default_catalogue_path", return_value=root / "catalogue.sqlite3"):
                coverage = inventory(graph, packets=list(folder.packets))
            self.assertEqual(coverage.recordings, 2)
            self.assertEqual(coverage.total, 2)
            self.assertEqual(coverage.chunks, 0)
            identified = inspect_packets(folder.packets, identified=True)
            self.assertTrue(all(row.preview_id for row in identified.recordings))
            replacement = project_pipeline_from_template(caracal, generic)
            self.assertEqual(replacement.stages[0], generic.stages[0])
            self.assertFalse(replacement.stages[1].parameters['is_caracal'])

    def test_missing_source_is_not_ready(self):
        with TemporaryDirectory() as tmp:
            result = check_setup(str(Path(tmp) / 'missing.wav'), '', source_kind='generic_audio_source')
            self.assertFalse(result.ready)
            self.assertTrue(result.error)

    def test_caracal_discovery_reuses_persistent_catalogue(self):
        from src.CaracalStreamer import CaracalStreamer
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / 'session-a'
            session.mkdir()
            (session / 'syslog.txt').write_text('log')
            missing = root / 'session-b' / 'aud0'
            missing.mkdir(parents=True)
            model = root / 'model.onnx'
            model.write_bytes(b'model')
            cache = RecordingInventoryCache(root / 'catalogue.sqlite3')
            packet = AudioPacket(recording_id='session-a', duration=120,
                                 audio_paths=[str(session / 'one.wav')],
                                 misc_metadata={'device_id': 'd1', 'syslog_file': str(session / 'syslog.txt')})
            with patch.object(CaracalStreamer, '_parse_syslog', return_value=[packet]) as parse:
                a = check_setup(str(root), str(model), inventory_cache=cache)
                b = check_setup(str(root), str(model), inventory_cache=cache)
                self.assertTrue(a.ready and b.ready)
                self.assertEqual(a.missing_count, 1)
                self.assertEqual(a.inspection, b.inspection)
                parse.assert_called_once()
                check_setup(str(root), str(model), inventory_cache=cache, refresh=True)
                self.assertEqual(parse.call_count, 2)

    def test_refresh_discovers_added_and_removed_generic_audio_without_fingerprinting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model.onnx'
            model.write_bytes(b'model')
            sf.write(root / 'old.wav', np.zeros(8000), 8000)
            with patch('src.AudioContentIdentity.identify_recordings', side_effect=AssertionError('fingerprinting')), \
                    patch('src.EmbeddingWorkPlanner.inventory', side_effect=AssertionError('coverage')):
                before = check_setup(str(root), str(model), source_kind='generic_audio_source')
                (root / 'old.wav').unlink()
                sf.write(root / 'new.wav', np.zeros(16000), 8000)
                after = check_setup(str(root), str(model), source_kind='generic_audio_source', refresh=True)
            self.assertEqual(before.inspection.recordings[0].name, 'old.wav')
            self.assertEqual(after.inspection.recordings[0].name, 'new.wav')
            self.assertEqual(after.inspection.total_duration, 2)
            self.assertIsNone(after.inspection.recordings[0].preview_id)
            self.assertIsNone(after.packets[0].audio_content_id)
