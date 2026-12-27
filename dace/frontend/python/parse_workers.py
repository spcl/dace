# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Workers that run independent parts of parsing at the same time.

Threads of a Python interpreter with a global interpreter lock run Python code one after the other, so the workers are
processes there, if the configuration selects them: copies of the current process (``fork``), which contain all Python
objects of the program and send their results back in serialized form. Threads are used if the interpreter has no such
lock.

As in ``make -j``, workers can start workers of their own, and all of them share one limit (see :class:`WorkerBudget`).
"""

import contextlib
import contextvars
import enum
import multiprocessing
import os
import pickle
import select
import signal
import struct
import sys
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from multiprocessing import connection
from typing import Any

from dace.cli.progress import hidden_progress, is_progress_thread
from dace.config import Config, inherited_by_threads

#: The format of a group number in the queue of a process pool. Reading so few bytes of a pipe is atomic.
_GROUP = struct.Struct("=I")

#: A pipe holds at least this many bytes, so the queue can be written before there are any workers
_PIPE_SIZE = 4096


class WorkerKind(enum.Enum):
    """How independent parts can run at the same time in this interpreter."""

    PROCESS = enum.auto()
    THREAD = enum.auto()


def available_worker_kind() -> WorkerKind | None:
    """
    Selects the kind of workers at run time, since a C extension can enable the global interpreter lock again.

    :return: The kind, or None if everything has to run in the current thread. Processes are only used if the
             configuration selects them (``frontend.parse_workers``). A process that has other Python threads cannot be
             copied, as they could hold a lock that no thread releases in the copy.
    """
    if sys.version_info >= (3, 13) and not sys._is_gil_enabled():
        return WorkerKind.THREAD
    if Config.get("frontend", "parse_workers") != "fork":
        return None
    if sys.platform == "darwin" or "fork" not in multiprocessing.get_all_start_methods():
        return None  # System libraries of macOS do not support copies of a process
    if any(
        thread is not threading.current_thread() and not is_progress_thread(thread) for thread in threading.enumerate()
    ):
        return None
    return WorkerKind.PROCESS


def configured_jobs() -> int:
    """The number of workers that can run at the same time (``frontend.parse_jobs``)."""
    jobs = Config.get("frontend", "parse_jobs")
    if jobs > 0:
        return jobs
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


class WorkerBudget:
    """
    The number of workers that may still be started, which a process shares with all copies of it.

    Each byte in a pipe stands for a worker. Every running worker has taken one byte, and returns it while it only waits
    for its own workers.
    """

    def __init__(self, jobs: int):
        """
        :param jobs: The largest number of workers that run at the same time, including the current thread.
        """
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)
        os.write(self._write, b"+" * (min(jobs, _PIPE_SIZE) - 1))

    def try_acquire(self) -> bool:
        """Takes a worker from the budget if there is one."""
        try:
            return bool(os.read(self._read, 1))
        except BlockingIOError:
            return False

    def acquire(self) -> None:
        """Waits until another worker is finished if necessary."""
        while not self.try_acquire():
            select.select([self._read], [], [])

    def release(self) -> None:
        """Returns a worker to the budget."""
        os.write(self._write, b"+")

    @contextlib.contextmanager
    def wait_for(self, lock: threading.RLock) -> Iterator[None]:
        """
        Holds a lock. Another worker can run while the current one waits for it, such as the one that holds the lock and
        waits for its own workers.
        """
        if not lock.acquire(blocking=False):
            self.release()
            lock.acquire()
            self.acquire()
        try:
            yield
        finally:
            lock.release()

    def close(self) -> None:
        """Closes the pipe."""
        os.close(self._read)
        os.close(self._write)


@dataclass
class TaskResult:
    """The result of a task that a worker completed."""

    value: Any
    warnings: list[tuple[Warning, type[Warning], str, int]] = field(default_factory=list)

    def show_warnings(self, shown: dict[Any, Any]) -> None:
        """
        Shows the warnings of the task, which a worker does not show itself, so that their order does not change.

        :param shown: The warnings that were already shown, which Python updates (see ``warnings.warn_explicit``).
        """
        for message, category, filename, line in self.warnings:
            warnings.warn_explicit(message, category, filename, line, registry=shown)


#: Runs in a worker. An exception means that there is no result.
Task = Callable[[], Any]


def run_groups(
    groups: Sequence[Sequence[Task]],
    kind: WorkerKind,
    budget: WorkerBudget,
    serialize: Callable[[Any], bytes] = pickle.dumps,
    deserialize: Callable[[bytes], Any] = pickle.loads,
) -> dict[tuple[int, int], TaskResult]:
    """
    Runs groups of tasks in workers, and waits for them.

    :param groups: The groups. The tasks of a group run in one worker, one after the other.
    :param kind: The kind of the workers.
    :param budget: Limits the number of workers. It contains the current thread, which does not run any task.
    :param serialize: Converts the result of a task to send it to this process.
    :param deserialize: Converts the result of a task back.
    :return: The results by the position of the group and of the task in the group. Tasks without a result either raised
             an exception, in which case the caller can run them again to see it, or were not started.
    """
    budget.release()  # The current thread only waits
    try:
        if kind is WorkerKind.THREAD:
            return _run_in_threads(groups, budget)
        return _run_in_processes(groups[: _PIPE_SIZE // _GROUP.size], budget, serialize, deserialize)
    finally:
        budget.acquire()


def _run_in_threads(groups: Sequence[Sequence[Task]], budget: WorkerBudget) -> dict[tuple[int, int], TaskResult]:
    results: dict[tuple[int, int], TaskResult] = {}

    def work(index: int) -> None:
        try:
            for position, task in enumerate(groups[index]):
                try:
                    with hidden_progress():
                        results[index, position] = TaskResult(task())
                except Exception:
                    pass  # There is no result
        finally:
            budget.release()

    threads: list[threading.Thread] = []
    # Each thread has the context variables of this one, such as the session, and the configuration
    with inherited_by_threads():
        creation_context = contextvars.copy_context()
    for index in range(len(groups)):
        budget.acquire()
        context = creation_context.copy()
        threads.append(threading.Thread(target=context.run, args=(work, index), daemon=True))
        threads[-1].start()
    for thread in threads:
        thread.join()
    return results


def _run_in_processes(
    groups: Sequence[Sequence[Task]],
    budget: WorkerBudget,
    serialize: Callable[[Any], bytes],
    deserialize: Callable[[bytes], Any],
) -> dict[tuple[int, int], TaskResult]:
    results: dict[tuple[int, int], TaskResult] = {}
    queue, queue_end = os.pipe()  # The numbers of the groups that no worker has started yet
    os.write(queue_end, b"".join(_GROUP.pack(index) for index in range(len(groups))))
    os.close(queue_end)
    workers: dict[connection.Connection, int] = {}

    def finish(receiver: connection.Connection) -> bool:
        """Waits until a worker exits, and returns whether it was successful."""
        _, status = os.waitpid(workers.pop(receiver), 0)
        receiver.close()
        budget.release()
        return status == 0

    unfinished = len(groups)  # The groups in the queue, and those that workers are running
    try:
        while True:
            while len(workers) < unfinished and budget.try_acquire():
                try:
                    receiver, process = _start_process(groups, queue, serialize)
                except OSError:  # Too many processes, or not enough memory
                    budget.release()
                    unfinished = 0
                    break
                workers[receiver] = process
            if not workers and unfinished <= 0:
                return results
            # A worker of another process can finish at any time, and make place for one of this process
            ready = connection.wait(list(workers), timeout=0.05 if len(workers) < unfinished else None)
            for receiver in ready:
                try:
                    message = receiver.recv_bytes()
                except (EOFError, OSError):
                    if finish(receiver):
                        unfinished = min(unfinished, len(workers))  # The queue is empty
                    else:
                        unfinished -= 1  # The process ended unexpectedly, and its group has no result
                    continue
                position, result = deserialize(message)
                if result is not None:
                    results[position] = result
                else:
                    unfinished -= 1
    finally:
        os.close(queue)
        for receiver, process in list(workers.items()):  # For example, after an interrupt by the user
            os.kill(process, signal.SIGKILL)
            finish(receiver)


def _start_process(
    groups: Sequence[Sequence[Task]], queue: int, serialize: Callable[[Any], bytes]
) -> tuple[connection.Connection, int]:
    """Copies the current process. The copy runs groups from the queue until it is empty."""
    receiver, sender = multiprocessing.Pipe(duplex=False)
    sys.stdout.flush()  # The copy would write the contents of the buffers again
    sys.stderr.flush()
    with warnings.catch_warnings():
        # Python warns about threads of C libraries, such as those of MPI. The copy does not call these libraries
        warnings.simplefilter("ignore", DeprecationWarning)
        process = os.fork()
    if process:
        sender.close()
        return receiver, process

    status = 1
    try:
        receiver.close()
        with hidden_progress():
            _work(groups, queue, sender, serialize)
        status = 0
    except BaseException:  # The other process runs the tasks without a result itself
        pass
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)  # Without the exit handlers of the original process


def _work(
    groups: Sequence[Sequence[Task]], queue: int, sender: connection.Connection, serialize: Callable[[Any], bytes]
) -> None:
    """The main loop of a worker process."""
    while number := os.read(queue, _GROUP.size):
        (index,) = _GROUP.unpack(number)
        for position, task in enumerate(groups[index]):
            try:
                with warnings.catch_warnings(record=True) as recorded:
                    value = task()
                shown = [(each.message, each.category, each.filename, each.lineno) for each in recorded]
                message = serialize(((index, position), TaskResult(value, shown)))
            except Exception:
                continue  # There is no result
            sender.send_bytes(message)
        sender.send_bytes(pickle.dumps(((index, -1), None)))
