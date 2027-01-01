"""Offline regression tests for RequestBatcher thread safety and approach keys."""

import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from optillm.batching import BatchRequest, BatchingError, RequestBatcher


def test_missing_and_explicit_none_approach_can_batch_together():
    """Requests omitting optillm_approach and setting 'none' share a queue."""
    batcher = RequestBatcher(max_batch_size=2, max_wait_ms=50, enable_logging=False)
    seen_batches = []

    def processor(requests):
        seen_batches.append(len(requests))
        return [{"ok": i} for i in range(len(requests))]

    batcher.set_processor(processor)
    barrier = threading.Barrier(2)

    def submit(req):
        barrier.wait(timeout=2.0)
        return batcher.add_request(req)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(submit, {"model": "test-model", "prompt": "a"})
            f2 = pool.submit(
                submit,
                {"model": "test-model", "prompt": "b", "optillm_approach": "none"},
            )
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)
            assert {r1["ok"], r2["ok"]} == {0, 1}
        assert seen_batches == [2]
    finally:
        batcher.shutdown()


def test_validate_batch_compatibility_rejects_distinct_approaches():
    batcher = RequestBatcher(max_batch_size=2, max_wait_ms=50, enable_logging=False)
    reqs = [
        BatchRequest(
            request_data={"model": "test-model", "optillm_approach": "bon"},
            future=None,
            timestamp=0.0,
            model="test-model",
            approach="bon",
        ),
        BatchRequest(
            request_data={"model": "test-model", "optillm_approach": "mcts"},
            future=None,
            timestamp=0.0,
            model="test-model",
            approach="mcts",
        ),
    ]
    with pytest.raises(BatchingError, match="different optillm approaches"):
        batcher._validate_batch_compatibility(reqs)


def test_concurrent_first_requests_create_single_queue_and_worker(monkeypatch):
    """Concurrent first requests for a queue key must create only one queue/worker."""
    batcher = RequestBatcher(max_batch_size=8, max_wait_ms=20, enable_logging=False)
    batcher.set_processor(lambda reqs: [{"n": i} for i in range(len(reqs))])

    orig_create = batcher._create_batch_processor
    create_calls = 0
    count_lock = threading.Lock()

    def slow_create(*args, **kwargs):
        nonlocal create_calls
        time.sleep(0.05)
        with count_lock:
            create_calls += 1
        return orig_create(*args, **kwargs)

    monkeypatch.setattr(batcher, "_create_batch_processor", slow_create)

    num_threads = 4
    start_barrier = threading.Barrier(num_threads)

    def submit(i):
        start_barrier.wait(timeout=5.0)
        return batcher.add_request({"model": "test-model", "prompt": f"req-{i}"})

    try:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(submit, i) for i in range(num_threads)]
            results = [f.result(timeout=5.0) for f in futures]

        assert len(results) == num_threads
        assert create_calls == 1
        assert len(batcher.queues) == 1
        assert len(batcher.batch_threads) == 1
    finally:
        batcher.shutdown()


def test_worker_does_not_orphan_queued_request_if_queue_entry_replaced(monkeypatch):
    """A request put in its queue must not hang if self.queues[key] is replaced."""
    batcher = RequestBatcher(max_batch_size=2, max_wait_ms=20, enable_logging=False)
    batcher.set_processor(lambda reqs: [{"ok": True} for _ in reqs])

    thread_started = threading.Event()
    release_thread = threading.Event()
    enqueued = threading.Event()

    super_start = threading.Thread.start
    super_put = queue.Queue.put

    def delayed_start(self):
        if getattr(self._target, "__name__", "") == "batch_processor":
            orig_target = self._target

            def gated_target():
                thread_started.set()
                release_thread.wait(timeout=2.0)
                orig_target()

            self._target = gated_target
        return super_start(self)

    def signalling_put(self, item, *args, **kwargs):
        res = super_put(self, item, *args, **kwargs)
        enqueued.set()
        return res

    monkeypatch.setattr(threading.Thread, "start", delayed_start)
    monkeypatch.setattr(queue.Queue, "put", signalling_put)

    result_future: Future = Future()

    def run_request():
        try:
            res = batcher.add_request({"model": "test-model", "prompt": "orphan-check"})
            result_future.set_result(res)
        except Exception as exc:
            result_future.set_exception(exc)

    caller = threading.Thread(target=run_request, daemon=True)
    try:
        caller.start()
        assert thread_started.wait(timeout=2.0)
        assert enqueued.wait(timeout=2.0)

        # Overwrite self.queues[key] after the request was queued but before the
        # worker enters its loop.
        batcher.queues["test-model:none"] = queue.Queue()
        release_thread.set()

        assert result_future.result(timeout=1.0) == {"ok": True}
    finally:
        release_thread.set()
        batcher.shutdown()


def test_shutdown_fails_pending_futures_instead_of_hanging():
    """Queued requests left when shutdown() is called should fail cleanly."""
    in_process = threading.Event()
    release_process = threading.Event()

    def processor(reqs):
        in_process.set()
        release_process.wait(timeout=2.0)
        return [{"ok": True} for _ in reqs]

    batcher = RequestBatcher(max_batch_size=1, max_wait_ms=20, enable_logging=False)
    batcher.set_processor(processor)

    q = queue.Queue()
    with batcher._lock:
        batcher.queues["test-model:none"] = q
        batcher._create_batch_processor("test-model:none", q)

    fut1: Future = Future()
    q.put(
        BatchRequest(
            request_data={"model": "test-model", "prompt": "active"},
            future=fut1,
            timestamp=time.time(),
            model="test-model",
            approach="none",
        )
    )
    assert in_process.wait(timeout=2.0)

    fut2: Future = Future()
    q.put(
        BatchRequest(
            request_data={"model": "test-model", "prompt": "pending"},
            future=fut2,
            timestamp=time.time(),
            model="test-model",
            approach="none",
        )
    )

    shutdown_thread = threading.Thread(target=batcher.shutdown)
    shutdown_thread.start()
    release_process.set()
    shutdown_thread.join(timeout=2.0)

    assert fut1.result(timeout=2.0) == {"ok": True}
    with pytest.raises(BatchingError, match="shutting down"):
        fut2.result(timeout=2.0)
