"""End-to-end check run only by the release builder in a fresh directory."""

from pathlib import Path


def check_release(main):
    # Windowed executables may have no stdout or stderr. Keep a log even
    # if a native runtime crashes before Python can report the exception.
    import traceback
    from contextlib import redirect_stdout, redirect_stderr

    with open("release.log", "x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                print("Starting desktop application")
                status = main()
                if status:
                    return status
                from tempfile import TemporaryDirectory
                with TemporaryDirectory(dir=Path.cwd()) as folder:
                    run(Path(folder))
                print("RELEASE TEST PASSED")
            except Exception:
                traceback.print_exc()
                return 1
    return 0


def run(workspace: Path):
    import numpy as np
    import onnxruntime as ort
    from src.CachedEmbeddingSource import open_embedding_corpus
    from src.EmbeddingWorkPlanner import IncrementalWork, inventory
    from src.PipelineDefinitions import _embedding_pipeline_definition
    from src.PipelineFactory import PipelineFactory
    from src.ProcessingIdentity import signature_key
    from src.RecordingContext import RecordingContext
    from src.ResourcePaths import resource_path

    print(f"ONNX Runtime {ort.__version__}, available providers {ort.get_available_providers()}")
    print("Loading bundled Perch with the application provider settings")
    definition = _embedding_pipeline_definition(
        data_root=str(resource_path("assets/dummy_data")),
        cache_directory=str(workspace / "embeddings"),
    )
    pipeline = PipelineFactory().build(definition)
    work = IncrementalWork(pipeline, lambda: None)
    providers = work.creator.session.get_providers()
    print("Session providers", providers)
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError("ONNX Runtime CPU fallback is missing")
    work.loader.incremental_work = work
    print("Embedding bundled recordings")
    packets, initial = work.prepare(pipeline)
    if initial.chunks or len(packets) < 3 or len(packets) != initial.recordings:
        raise RuntimeError(f"Expected fresh, available demo recordings, got {initial}")
    pipeline.head.stream(packets)
    pipeline.flush()
    coverage = inventory(pipeline, packets=packets)
    if not coverage.complete or not coverage.chunks:
        raise RuntimeError(f"Incomplete demo embeddings: {coverage}")
    context = RecordingContext.from_pipeline(work.loader, work.creator, packets)
    corpus = open_embedding_corpus(work.cache, context.space, recording_ids=context.packets)
    for batch in corpus.iter_batches():
        if not np.isfinite(batch.vectors).all():
            raise RuntimeError("Perch produced non-finite embeddings")
    signature = signature_key(work.creator.processing_signature)
    _score_and_reopen(workspace, definition, signature, corpus, coverage.chunks)


def _score_and_reopen(workspace, definition, signature, corpus, expected):
    from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier
    from src.DetectionScanner import DetectionScanner
    from src.DetectionStore import DetectionStore
    from src.ModelLibrary import import_shared_model, published_models
    from src.ProjectFile import ProjectFile
    from src.ResourcePaths import resource_path

    print(f"Loading bundled Lion and scoring {expected} chunks")
    models = published_models(resource_path("assets/models"), signature)
    lion = next((m for m in models if m.source.name == "Lion.audioclassifier"), None)
    if not lion or not lion.compatible:
        raise RuntimeError("Bundled Lion is missing or incompatible with the Perch pipeline")
    classifiers = ActiveLearningClassifierStore(workspace / ProjectFile.CLASSIFIERS)
    detections = DetectionStore(workspace / ProjectFile.DETECTIONS)
    item, _ = import_shared_model(lion.source, classifiers, classifiers.load(),
                                  context_signature=signature)
    classifier = BinaryEmbeddingClassifier(item.classifier_parameters)
    classifier.restore_state(classifiers.load_model_state(item.classifier_id))
    # Keep every probability. No assumptions about species in the demo audio.
    run = DetectionScanner(corpus=corpus, classifier=classifier, store=detections,
                           classifier_id=item.classifier_id).scan(threshold=0.0)
    if run.scored_count != expected or run.detection_count != expected:
        raise RuntimeError(f"Expected {expected} scores, got {run}")

    print("Saving and reopening project")
    project = workspace / ("Demo" + ProjectFile.EXTENSION)
    ProjectFile.save(project, pipelines=(definition,), detection_store=detections,
                     classifier_store=classifiers, session={})
    restored = workspace / "reopened"
    payload = ProjectFile.open_into(project, restored)
    if payload["pipelines"] != [definition.to_dict()]:
        raise RuntimeError("Pipeline changed after reopening")
    saved = ActiveLearningClassifierStore(restored / ProjectFile.CLASSIFIERS)
    if [model.classifier_id for model in saved.load()] != [item.classifier_id]:
        raise RuntimeError("Lion missing after reopening")
    classifier.restore_state(saved.load_model_state(item.classifier_id))
    if DetectionStore(restored / ProjectFile.DETECTIONS).count_detections(run.run_id) != expected:
        raise RuntimeError("Detection count changed after reopening")
