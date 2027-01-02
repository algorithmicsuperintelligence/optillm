import copy
import json
import logging
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Global logger instance - will be set by optillm.py
_global_logger: Optional['ConversationLogger'] = None


def _close_fd_box(fd_box: List[int]) -> None:
    """Idempotently close a file descriptor stored in a single-element list."""
    fd = fd_box[0]
    if fd >= 0:
        fd_box[0] = -1
        try:
            os.close(fd)
        except OSError:
            pass


@dataclass
class ConversationEntry:
    """Represents a single conversation entry being logged"""
    request_id: str
    timestamp: str
    approach: str
    model: str
    client_request: Dict[str, Any]
    provider_calls: List[Dict[str, Any]] = field(default_factory=list)
    final_response: Optional[Dict[str, Any]] = None
    total_duration_ms: Optional[int] = None
    error: Optional[str] = None
    start_time: float = field(default_factory=time.time)


class ConversationLogger:
    """
    Logger for OptiLLM conversations including all provider interactions and metadata.

    Logs are saved in JSONL format (one JSON object per line) with daily rotation.
    Each entry contains the full conversation including all intermediate provider calls.
    """

    def __init__(self, log_dir: Path, enabled: bool = False):
        self.enabled = enabled
        self.log_dir = log_dir
        self.active_entries: Dict[str, ConversationEntry] = {}
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._fd_box: List[int] = [-1]
        self._current_log_path: Optional[Path] = None
        # Incremental per-file accounting: path -> (st_ino, st_size, entry_count)
        self._file_stats: Dict[Path, Tuple[int, int, int]] = {}
        self._fd_finalizer = weakref.finalize(self, _close_fd_box, self._fd_box)

        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Conversation logging enabled. Logs will be saved to: {self.log_dir}")
        else:
            logger.debug("Conversation logging disabled")

    def close(self) -> None:
        """Close any open log file handle."""
        with self._io_lock:
            _close_fd_box(self._fd_box)
            self._current_log_path = None

    def _get_log_file_path(self, timestamp: datetime = None) -> Path:
        """Get the log file path for a given timestamp (defaults to now)"""
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        date_str = timestamp.strftime("%Y-%m-%d")
        return self.log_dir / f"conversations_{date_str}.jsonl"

    def _generate_request_id(self) -> str:
        """Generate a unique request ID"""
        return f"req_{os.urandom(4).hex()}"

    def start_conversation(self,
                          client_request: Dict[str, Any],
                          approach: str,
                          model: str) -> str:
        """
        Start logging a new conversation.

        Args:
            client_request: The original request from the client
            approach: The optimization approach being used
            model: The model name

        Returns:
            str: Unique request ID for this conversation
        """
        if not self.enabled:
            return ""

        request_id = self._generate_request_id()
        timestamp = datetime.now(timezone.utc).isoformat()

        entry = ConversationEntry(
            request_id=request_id,
            timestamp=timestamp,
            approach=approach,
            model=model,
            client_request=client_request.copy()
        )

        with self._lock:
            self.active_entries[request_id] = entry

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Started conversation logging for request {request_id}")
        return request_id

    def log_provider_call(self,
                         request_id: str,
                         provider_request: Dict[str, Any],
                         provider_response: Dict[str, Any]) -> None:
        """
        Log a provider API call and response.

        Args:
            request_id: The request ID for this conversation
            provider_request: The request sent to the provider
            provider_response: The response received from the provider
        """
        if not self.enabled or not request_id:
            return

        call_timestamp = datetime.now(timezone.utc).isoformat()
        req_copy = provider_request and provider_request.copy() or None
        resp_copy = provider_response and copy.copy(provider_response) or None  # Responses are usually strs or dicts

        with self._lock:
            entry = self.active_entries.get(request_id)
            if not entry:
                logger.warning(f"No active conversation found for request {request_id}")
                return

            call_number = len(entry.provider_calls) + 1
            call_data = {
                "call_number": call_number,
                "timestamp": call_timestamp,
                "request": req_copy,
                "response": resp_copy,
            }
            entry.provider_calls.append(call_data)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Logged provider call #{call_number} for request {request_id}")

    def log_final_response(self,
                          request_id: str,
                          final_response: Dict[str, Any]) -> None:
        """
        Log the final response sent back to the client.

        Args:
            request_id: The request ID for this conversation
            final_response: The final response sent back to the client
        """
        if not self.enabled or not request_id:
            return

        final_copy = final_response.copy()
        final_copy["timestamp"] = datetime.now(timezone.utc).isoformat()

        with self._lock:
            entry = self.active_entries.get(request_id)
            if not entry:
                logger.warning(f"No active conversation found for request {request_id}")
                return

            entry.final_response = final_copy

    def log_error(self, request_id: str, error: str) -> None:
        """
        Log an error for this conversation.

        Args:
            request_id: The request ID for this conversation
            error: Error message or description
        """
        if not self.enabled or not request_id:
            return

        with self._lock:
            entry = self.active_entries.get(request_id)
            if not entry:
                logger.warning(f"No active conversation found for request {request_id}")
                return

            entry.error = error

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Logged error for request {request_id}: {error}")

    def finalize_conversation(self, request_id: str) -> None:
        """
        Finalize and save the conversation to disk.

        Args:
            request_id: The request ID for this conversation
        """
        if not self.enabled or not request_id:
            return

        with self._lock:
            entry = self.active_entries.pop(request_id, None)
            if not entry:
                logger.warning(f"No active conversation found for request {request_id}")
                return

        # Calculate duration, build payload, and serialize JSON completely outside
        # both _lock and _io_lock so concurrent requests are never stalled.
        entry.total_duration_ms = int((time.time() - entry.start_time) * 1000)
        log_entry = {
            "timestamp": entry.timestamp,
            "request_id": entry.request_id,
            "approach": entry.approach,
            "model": entry.model,
            "client_request": entry.client_request,
            "provider_calls": entry.provider_calls,
            "final_response": entry.final_response,
            "total_duration_ms": entry.total_duration_ms,
            "error": entry.error
        }

        serialized = json.dumps(log_entry, separators=(',', ':')) + '\n'
        self._write_serialized_entry(serialized)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Finalized conversation for request {request_id}")

    def _open_log_fd(self, log_file_path: Path) -> Tuple[int, int, int, int]:
        """Open (or rotate to) log_file_path in O_APPEND mode and return (fd, ino, size, existing_entries)."""
        if self._fd_box[0] >= 0:
            _close_fd_box(self._fd_box)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        try:
            fd = os.open(log_file_path, flags, 0o644)
        except FileNotFoundError:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(log_file_path, flags, 0o644)

        st = os.fstat(fd)
        existing = self._count_nonblank_lines(log_file_path) if st.st_size > 0 else 0
        self._fd_box[0] = fd
        self._current_log_path = log_file_path
        self._file_stats[log_file_path] = (st.st_ino, st.st_size, existing)
        return fd, st.st_ino, st.st_size, existing

    def _write_serialized_entry(self, serialized_line: str) -> None:
        """Append a pre-serialized JSONL line using a persistent O_APPEND descriptor."""
        payload = serialized_line.encode('utf-8')
        line_count = 1 if serialized_line.strip() else 0
        with self._io_lock:
            try:
                log_file_path = self._get_log_file_path()
                if self._fd_box[0] < 0 or self._current_log_path != log_file_path:
                    fd, ino, prev_size, base_count = self._open_log_fd(log_file_path)
                else:
                    fd = self._fd_box[0]
                    cached = self._file_stats.get(log_file_path)
                    if cached is not None:
                        ino, prev_size, base_count = cached
                    else:
                        st = os.fstat(fd)
                        ino = st.st_ino
                        prev_size = st.st_size
                        base_count = self._count_nonblank_lines(log_file_path) if prev_size > 0 else 0

                written = 0
                while written < len(payload):
                    n = os.write(fd, payload[written:])
                    if n <= 0:
                        raise OSError("Short write to conversation log file")
                    written += n

                # Update incremental byte offset and entry count in O(1) without an extra fstat.
                self._file_stats[log_file_path] = (ino, prev_size + written, base_count + line_count)

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"Wrote log entry to {log_file_path}")
            except Exception as e:
                logger.error(f"Failed to write log entry: {e}")

    def _write_log_entry(self, log_entry: Dict[str, Any]) -> None:
        """Write a log entry dict to the appropriate JSONL file."""
        try:
            serialized = json.dumps(log_entry, separators=(',', ':')) + '\n'
        except Exception as e:
            logger.error(f"Failed to serialize log entry: {e}")
            return
        self._write_serialized_entry(serialized)

    @staticmethod
    def _count_nonblank_lines(path: Path, start_offset: int = 0) -> int:
        """Count non-blank lines in a file starting at start_offset using binary reads."""
        count = 0
        with open(path, 'rb') as f:
            if start_offset:
                f.seek(start_offset)
            for line in f:
                if line.strip():
                    count += 1
        return count

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about conversation logging"""
        with self._lock:
            active_count = len(self.active_entries)

        stats = {
            "enabled": self.enabled,
            "log_dir": str(self.log_dir),
            "active_conversations": active_count
        }

        if self.enabled:
            with self._io_lock:
                log_files = list(self.log_dir.glob("conversations_*.jsonl"))
                seen_paths = set(log_files)
                # Prune entries for deleted files
                for stale in list(self._file_stats.keys()):
                    if stale not in seen_paths:
                        del self._file_stats[stale]

                total_entries = 0
                for log_file in log_files:
                    try:
                        st = log_file.stat()
                        cached = self._file_stats.get(log_file)
                        if cached is not None:
                            c_ino, c_size, c_count = cached
                            if c_ino == st.st_ino and c_size == st.st_size:
                                total_entries += c_count
                                continue
                            if c_ino == st.st_ino and st.st_size > c_size:
                                delta = self._count_nonblank_lines(log_file, start_offset=c_size)
                                new_count = c_count + delta
                                self._file_stats[log_file] = (st.st_ino, st.st_size, new_count)
                                total_entries += new_count
                                continue

                        count = self._count_nonblank_lines(log_file)
                        self._file_stats[log_file] = (st.st_ino, st.st_size, count)
                        total_entries += count
                    except Exception:
                        pass

            stats.update({
                "log_files_count": len(log_files),
                "total_entries_approximate": total_entries
            })

        return stats


# Module-level functions for easy access from approach modules
def set_global_logger(logger_instance: 'ConversationLogger') -> None:
    """Set the global logger instance (called by optillm.py)"""
    global _global_logger
    _global_logger = logger_instance


def log_provider_call(request_id: str, provider_request: Dict[str, Any], provider_response: Dict[str, Any]) -> None:
    """Log a provider call using the global logger instance"""
    if _global_logger and _global_logger.enabled:
        _global_logger.log_provider_call(request_id, provider_request, provider_response)


def log_error(request_id: str, error_message: str) -> None:
    """Log an error using the global logger instance"""
    if _global_logger and _global_logger.enabled:
        _global_logger.log_error(request_id, error_message)
