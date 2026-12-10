"""Full-dataset embedding precomputation entry point."""

from src.PipelineDefinitions import get_pipeline_definitions
from src.PipelineFactory import PipelineFactory
from src.EmbeddingWorkPlanner import IncrementalWork
from src.PreparationProgress import PreparationReporter


def main():
    """Run the canonical embedding pipeline over the complete data source."""

    definition = get_pipeline_definitions()[0]
    pipeline = PipelineFactory().build(definition)

    print(
        pipeline.get_config_json()
    )

    work = IncrementalWork(pipeline, lambda: None)
    work.loader.incremental_work = work
    reporter = PreparationReporter(lambda state: print(state.status, flush=True))
    try:
        packets, _ = work.prepare(pipeline, reporter=reporter)
        pipeline.head.stream(packets)
    finally:
        pipeline.flush()


if __name__ == "__main__":
    main()
