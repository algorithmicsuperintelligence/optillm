"""Concurrency, lock-decoupling, rotation, and incremental stats tests for ConversationLogger."""

import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from optillm.conversation_logger import ConversationLogger


def test_concurrent_writes_produce_valid_jsonl_and_exact_stats():
    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(tmp)
        cl = ConversationLogger(log_dir, enabled=True)
        try:
            n_threads = 8
            per_thread = 25
            errors = []

            def worker(tid: int) -> None:
                try:
                    for i in range(per_thread):
                        rid = cl.start_conversation(
                            {"thread": tid, "seq": i, "payload": "x" * 200},
                            approach="moa",
                            model="test-model",
                        )
                        cl.log_provider_call(rid, {"q": i}, {"a": i * 2})
                        cl.log_final_response(rid, {"answer": i * 2})
                        cl.finalize_conversation(rid)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            stats = cl.get_stats()
            assert stats["active_conversations"] == 0
            assert stats["log_files_count"] == 1
            assert stats["total_entries_approximate"] == n_threads * per_thread

            log_files = list(log_dir.glob("conversations_*.jsonl"))
            assert len(log_files) == 1
            seen_ids = set()
            with open(log_files[0], "r", encoding="utf-8") as f:
                lines = [line for line in f if line.strip()]
            assert len(lines) == n_threads * per_thread
            for line in lines:
                record = json.loads(line)
                seen_ids.add(record["request_id"])
                assert record["final_response"]["timestamp"]
                assert record["provider_calls"][0]["call_number"] == 1
            assert len(seen_ids) == n_threads * per_thread
        finally:
            cl.close()


def test_utc_daily_rotation_closes_old_fd_and_updates_stats():
    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(tmp)
        cl = ConversationLogger(log_dir, enabled=True)
        try:
            day1 = datetime(2025, 1, 27, 23, 59, 59, tzinfo=timezone.utc)
            day2 = datetime(2025, 1, 28, 0, 0, 1, tzinfo=timezone.utc)

            closed_fds = []
            orig_close = os.close
            def spy_close(fd):
                closed_fds.append(fd)
                return orig_close(fd)

            with patch("optillm.conversation_logger.datetime") as mock_dt, \
                 patch("optillm.conversation_logger.os.close", side_effect=spy_close):
                mock_dt.now.return_value = day1
                mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
                r1 = cl.start_conversation({"msg": "d1"}, "none", "m")
                cl.finalize_conversation(r1)
                fd1 = cl._fd_box[0]
                assert fd1 >= 0

                mock_dt.now.return_value = day2
                r2 = cl.start_conversation({"msg": "d2"}, "none", "m")
                cl.finalize_conversation(r2)
                fd2 = cl._fd_box[0]
                assert fd2 >= 0
                assert cl._current_log_path == log_dir / "conversations_2025-01-28.jsonl"
                assert fd1 in closed_fds
                # After close(), active fd2 is also closed.
                cl.close()
                assert fd2 in closed_fds

            stats = cl.get_stats()
            assert stats["log_files_count"] == 2
            assert stats["total_entries_approximate"] == 2

            d1_lines = (log_dir / "conversations_2025-01-27.jsonl").read_text(encoding="utf-8").splitlines()
            d2_lines = (log_dir / "conversations_2025-01-28.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(d1_lines) == 1 and json.loads(d1_lines[0])["request_id"] == r1
            assert len(d2_lines) == 1 and json.loads(d2_lines[0])["request_id"] == r2
        finally:
            cl.close()


def test_get_stats_incremental_tracking_handles_external_appends_and_deletes():
    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(tmp)
        hist = log_dir / "conversations_2025-01-01.jsonl"
        hist.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")

        cl = ConversationLogger(log_dir, enabled=True)
        try:
            # Cold read counts historical non-blank lines once
            s1 = cl.get_stats()
            assert s1["log_files_count"] == 1
            assert s1["total_entries_approximate"] == 2

            # Second call hits cached size without recounting
            called = []
            orig_count = cl._count_nonblank_lines
            def spy_count(path, start_offset=0):
                called.append((path, start_offset))
                return orig_count(path, start_offset=start_offset)

            cl._count_nonblank_lines = spy_count
            s2 = cl.get_stats()
            assert s2["total_entries_approximate"] == 2
            assert called == []

            # External append reads ONLY the newly appended tail
            with open(hist, "a", encoding="utf-8") as f:
                f.write('{"a":3}\n{"a":4}\n')
            s3 = cl.get_stats()
            assert s3["total_entries_approximate"] == 4
            assert len(called) == 1 and called[0][1] > 0

            # External deletion prunes stale file entry
            hist.unlink()
            s4 = cl.get_stats()
            assert s4["log_files_count"] == 0
            assert s4["total_entries_approximate"] == 0
            assert hist not in cl._file_stats
        finally:
            cl.close()


def test_disk_io_stall_does_not_block_concurrent_active_entry_operations():
    with tempfile.TemporaryDirectory() as tmp:
        cl = ConversationLogger(Path(tmp), enabled=True)
        entered_io = threading.Event()
        release_io = threading.Event()
        orig_write = cl._write_serialized_entry

        def stalled_write(serialized_line: str) -> None:
            entered_io.set()
            release_io.wait(timeout=5.0)
            orig_write(serialized_line)

        cl._write_serialized_entry = stalled_write
        try:
            r_slow = cl.start_conversation({"k": "slow"}, "moa", "m")
            writer = threading.Thread(target=cl.finalize_conversation, args=(r_slow,))
            writer.start()
            assert entered_io.wait(timeout=2.0)

            # While disk I/O is blocked on r_slow, other threads must NOT block on _lock.
            t0 = time.perf_counter()
            r_fast = cl.start_conversation({"k": "fast"}, "bon", "m")
            cl.log_provider_call(r_fast, {"p": 1}, {"r": 2})
            cl.log_final_response(r_fast, {"ok": True})
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.05, f"Active entry operations blocked on disk I/O: {elapsed:.3f}s"

            release_io.set()
            writer.join(timeout=5.0)
            cl.finalize_conversation(r_fast)
            assert cl.get_stats()["total_entries_approximate"] == 2
        finally:
            release_io.set()
            cl.close()
