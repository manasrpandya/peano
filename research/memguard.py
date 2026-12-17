"""Per-problem memory guard for evaluation.

Why: with induced tactics, upstream `Tactic.execute` enumerates every trace of nested
tactics (tactics.py `_run_trace`), cloning the universe for each one. On a few problems
this explodes combinatorially: one search grew to ~9.5 GB RSS and was killed (R2 training
searcher, R4 trainer, post-hoc evals). The guard aborts only such a problem, which is
counted as a failure and reported separately (`memory_aborted`). Searches that stay
under the limit are unaffected.

Mechanism: a daemon thread polls this process's RSS; above the limit it calls
`_thread.interrupt_main()`, which raises KeyboardInterrupt in the main thread at the
next Python bytecode (tactic execution is Python code calling into Rust step by step,
so this happens within milliseconds). Afterwards memory is returned with malloc_trim.
"""
import _thread
import ctypes
import gc
import threading
import time


def rss_mb() -> float:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * 4096 / 2**20


def _trim():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


class MemoryLimitExceeded(Exception):
    pass


class MemGuard:
    """with MemGuard(growth_mb): ... -> raises MemoryLimitExceeded if RSS grows by more than
    growth_mb over its value at entry. After catching, call memguard.release() outside the
    except block (the traceback keeps the search's objects alive until then)."""

    def __init__(self, growth_mb: float, poll_s: float = 0.05):
        self.growth_mb = growth_mb
        self.poll_s = poll_s
        self.tripped = False
        self.peak_mb = 0.0
        self._stop = threading.Event()

    def _watch(self):
        while not self._stop.is_set():
            r = rss_mb()
            self.peak_mb = max(self.peak_mb, r)
            if r > self.limit_mb and not self.tripped:
                self.tripped = True
                _thread.interrupt_main()
                return
            time.sleep(self.poll_s)

    def __enter__(self):
        _trim()
        self.start_mb = rss_mb()
        self.limit_mb = self.start_mb + self.growth_mb
        self._t = threading.Thread(target=self._watch, daemon=True)
        self._t.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._t.join()
        if self.tripped:
            if exc_type is KeyboardInterrupt or exc_type is None:
                raise MemoryLimitExceeded(f'RSS grew by more than {self.growth_mb} MB')
        return False


def release():
    """Return freed memory to the OS (call after the except block that caught the abort)."""
    _trim()
    return rss_mb()
