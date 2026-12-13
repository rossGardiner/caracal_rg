"""Linux peak RSS benchmark. Run in separate processes from the project root.

python -m scripts.benchmark_partitions
python -m scripts.benchmark_partitions --random
"""
import argparse
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.Partitions import PartitionCatalog


def report(stage):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f'{stage} peak RSS {peak:.2f} MiB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random', action='store_true', help='Sample half the available chunks')
    args = parser.parse_args()
    count = 350_000
    packet = SimpleNamespace(duration=2 * count if args.random else count, audio_content_id='b' * 64)
    context = SimpleNamespace(space=EmbeddingSpaceKey('x', 'y'), grid=CanonicalChunkGrid(1),
                              packets={'a' * 64: packet})
    report('Baseline')
    catalog = PartitionCatalog().create(context, 'test', random_count=count if args.random else None)
    assert len(catalog.get(1).members) == count
    report('Creation')
    data = catalog.to_dict()
    report('Dictionary')
    assert PartitionCatalog.from_dict(data) == catalog
    session = {'partitions': data}
    encoded = (json.dumps({'session': session}, indent=2, ensure_ascii=False) + '\n').encode()
    report('JSON')
    print(f'Inline comparison JSON {len(encoded):,} bytes')

    # Import storage dependencies only after measuring the catalog itself.
    from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
    from src.DetectionStore import DetectionStore
    from src.ProjectFile import ProjectFile

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / 'test.audioproj'
        ProjectFile.save(path, pipelines=[], session=session,
                         detection_store=DetectionStore(folder / 'd.db'),
                         classifier_store=ActiveLearningClassifierStore(folder / 'c.db'))
        opened = ProjectFile.open_into(path, folder / 'open')
        assert PartitionCatalog.from_dict(opened['session']['partitions']) == catalog
        report('Save and reopen')
        print(f'Archive {path.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
