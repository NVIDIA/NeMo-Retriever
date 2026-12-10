"""Spool ownership follows backend completion, never iterator exhaustion."""

from pathlib import Path
from queue import SimpleQueue
import pyarrow as pa
import pytest
from nemo_retriever.graph.executor import _StreamingVdbActor, _write_stream_spool_batch, _STREAM_INGEST_QUEUE_END


class Backend:
    def __init__(self, fail=False):
        self.fail = fail

    def _stream_ingest_prepared(self, batches, *, on_batch_committed=None):
        for batch in batches:
            assert batch.column("text").to_pylist() == ["value"]
            if self.fail:
                raise RuntimeError("bulk failed after consuming input")
            if on_batch_committed:
                on_batch_committed()


@pytest.mark.parametrize("fail", [False, True])
def test_spool_is_released_only_after_successful_backend_return(tmp_path, fail):
    item = _write_stream_spool_batch(pa.table({"text": ["value"]}), tmp_path, 0)
    q = SimpleQueue()
    q.put(item)
    q.put(_STREAM_INGEST_QUEUE_END)
    acknowledgments = SimpleQueue()
    actor = _StreamingVdbActor(Backend, {"fail": fail}, prepared=True)
    if fail:
        with pytest.raises(RuntimeError, match="bulk failed"):
            actor.consume(q, acknowledgments)
        assert Path(item.path).exists()
        assert acknowledgments.empty()
    else:
        actor.consume(q, acknowledgments)
        assert not Path(item.path).exists()
        assert acknowledgments.get() == item.bytes
        assert acknowledgments.empty()
