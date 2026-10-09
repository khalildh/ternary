"""Tasks and channels for the interpreter: green threads under a deterministic scheduler.

Every task runs on its own Python thread, but exactly one holds the baton at a time: a task
runs until it blocks (recv on an empty channel, join on an unfinished task, recv_timeout) or,
in a seeded run, until the scheduler preempts it at a yield point (a loop iteration, a call,
a channel operation). The next task is the oldest ready one (seed None: a fixed FIFO order) or
a random ready one (seed given: `random.Random(seed)`), so every run is reproducible from its
seed and many seeds explore many interleavings (`run_schedules`).

Time is virtual: recv_timeout(c, ms) only times out when no task can run any more; the clock
then jumps to the earliest deadline. So a timeout means "nothing could have arrived", which
makes "some workers never answer" deterministic. When every task is blocked and no timeout is
pending, the program has deadlocked: that is a runtime error. When the main program ends, the
remaining tasks are abandoned (as when a compiled program returns from main).

Values crossing a task boundary (spawn arguments, sent messages, join results) are copied if
they are mutable (lists, int / float vectors, and records / sum values / tuples holding them,
deeply: copy_value), so tasks never share mutable state; everything else is immutable.
"""

import random
import threading
from collections import deque

from . import datatypes as D
from . import maps
from .runtime import FALSE, TRUE, UNKNOWN, Logic, TernError
from .tensors import FloatVector, IntVector

YIELD_PROBABILITY = 0.25  # seeded runs: chance of a preemption at each yield point


def _type_name(v):
    from .interp import type_name
    return type_name(v)


class _Killed(BaseException):
    """Unwinds an abandoned task's thread when the program ends."""


class TaskError(TernError):
    """A runtime error raised in a task, re-raised in main unchanged (it already has its position)."""

    def __init__(self, err):
        Exception.__init__(self, str(err))
        self.file = getattr(err, "file", None)


class Channel:
    __slots__ = ("queue", "waiters", "closed")

    def __init__(self):
        self.queue, self.waiters, self.closed = deque(), deque(), False

    def __repr__(self):
        return "<chan>"


class Recv:
    """Result of try_recv / recv_timeout: ok is true (value received), unknown (no message
    yet) or false (the channel is closed and drained)."""
    __slots__ = ("ok", "value")

    def __init__(self, ok, value=None):
        self.ok, self.value = ok, value

    def __repr__(self):
        return f"<recv {self.ok}>"


class Task:
    __slots__ = ("func", "args", "pos", "thread", "sem", "done", "result", "joiners", "wake", "killed",
                 "error", "deadline", "is_main", "name", "rng")

    def __init__(self, func=None, args=(), pos=None, is_main=False):
        self.func, self.args, self.pos, self.is_main = func, args, pos, is_main
        self.thread, self.sem = None, threading.Semaphore(0)
        self.done, self.result, self.joiners = False, None, []
        self.wake, self.killed, self.error, self.deadline = None, False, None, None
        self.rng = None  # its random generator (stdlib.RngState); main's is the interpreter's first one

    def __repr__(self):
        return "<task>"


def copy_value(v):
    """Mutable values are copied (deeply) when they cross a task boundary: lists, int / float
    vectors, maps / sets (keys are immutable; values are copied), and the records, sum values and tuples that hold them, at any depth (as the compiled
    code does from the static type). Everything else is immutable, or a channel / task handle."""
    t = type(v)
    if t is list:
        return [copy_value(x) for x in v]
    if t is tuple:
        return tuple(copy_value(x) for x in v)
    if t is D.Variant:
        return D.Variant(v.tname, v.ctor, v.tag, tuple(copy_value(x) for x in v.args)) if v.args else v
    if t is D.RecordVal:
        return D.RecordVal(v.tname, {k: copy_value(x) for k, x in v.fields.items()})
    if t is IntVector:
        return IntVector(v.values)
    if t is FloatVector:
        return FloatVector(v.data.copy())
    if t is Recv:
        return Recv(v.ok, copy_value(v.value))
    if isinstance(v, maps.TMap):
        return maps.copy(v, copy_value)
    return v


class Scheduler:
    def __init__(self, interp, seed=None):
        self.interp = interp
        self.rng = random.Random(seed) if seed is not None else None
        self.main = Task(is_main=True)
        self.main.rng = interp.rng.st
        self.current = self.main
        self.ready = deque()
        self.timers = []  # tasks blocked in recv_timeout
        self.now = 0  # virtual milliseconds
        self.started = []

    # -- switching
    def _pick(self):
        if self.ready:
            if self.rng is None:
                return self.ready.popleft()
            i = self.rng.randrange(len(self.ready))
            t = self.ready[i]
            del self.ready[i]
            return t
        if self.timers:  # nothing can run: the earliest timeout fires
            t = min(self.timers, key=lambda t: t.deadline)
            self.timers.remove(t)
            self.now = max(self.now, t.deadline)
            t.wake = ("timeout",)
            return t
        return None

    def _resume(self, t):
        self.current = t
        self.interp.rng.st = t.rng  # random numbers: each task draws from its own generator
        if t.thread is None and not t.is_main:
            t.thread = threading.Thread(target=self._body, args=(t,), daemon=True)
            self.started.append(t)
            t.thread.start()
        else:
            t.sem.release()

    def _wait(self, me):
        me.sem.acquire()
        if me.killed:
            raise _Killed()
        if me.error is not None:
            err, me.error = me.error, None
            raise err

    def _switch(self):
        """The current task stops running (it is blocked, or already back in the ready queue)."""
        me = self.current
        nxt = self._pick()
        if nxt is None:  # every task is blocked: main must be too
            err = TernError("deadlock: every task is blocked (recv / join with nothing that could wake it)")
            if me is self.main:
                raise err
            self.main.error = err
            nxt = self.main
        if nxt is me:
            self.current = me
            if me.error is not None:
                err, me.error = me.error, None
                raise err
            return
        self._resume(nxt)
        self._wait(me)

    def _block(self):
        self._switch()
        w, self.current.wake = self.current.wake, None
        return w

    def maybe_yield(self):
        """A preemption point (only seeded runs preempt)."""
        if self.rng is not None and self.ready and self.rng.random() < YIELD_PROBABILITY:
            self.ready.append(self.current)
            self._switch()

    def poll_yield(self):
        """A poll found nothing (try_recv was unknown): let another task run, so a loop that polls
        makes progress. If only timed waits are left, polling lets virtual time pass: the earliest
        timeout fires."""
        if self.ready or self.timers:
            me = self.current
            nxt = self._pick()
            self.ready.append(me)
            self._resume(nxt)
            self._wait(me)

    def _make_ready(self, t, wake):
        t.wake = wake
        if t in self.timers:
            self.timers.remove(t)
        self.ready.append(t)

    def _body(self, t):
        try:
            try:
                result = self.interp.call(t.func, t.args, t.pos)
            except TernError as e:
                return self._fail(e)
            except RecursionError:  # as on the main thread and compiled (tern/rt.c): no position
                from .interp import STACK_OVERFLOW
                return self._fail(TernError(STACK_OVERFLOW))
            t.done, t.result = True, result
            for j in t.joiners:
                self._make_ready(j, ("done",))
            t.joiners = []
            nxt = self._pick()
            if nxt is None:
                self.main.error = TernError("deadlock: every task is blocked (recv / join with nothing that could wake it)")
                nxt = self.main
            self._resume(nxt)
        except _Killed:
            pass

    def _fail(self, err):
        """A runtime error in a task ends the whole program (with that error, raised in main)."""
        self.main.error = TaskError(err)
        if self.main in self.ready:
            self.ready.remove(self.main)
        self._resume(self.main)

    def shutdown(self):
        """The main program ended: unwind every task thread that is still parked."""
        for t in self.started:
            if t.thread.is_alive() and not t.done:
                t.killed = True
                t.sem.release()
        for t in self.started:
            t.thread.join(timeout=5)

    # -- operations (the builtins)
    def spawn(self, f, args, pos):
        t = Task(f, [copy_value(a) for a in args], pos)
        t.rng = self.interp.rng.child()
        self.ready.append(t)
        self.maybe_yield()
        return t

    def join(self, t):
        if not isinstance(t, Task) or t.is_main:
            raise TernError(f"join() needs a task, got {_type_name(t)}")
        if not t.done:
            t.joiners.append(self.current)
            self._block()
        else:
            self.maybe_yield()
        return copy_value(t.result)

    def chan(self):
        return Channel()

    def _need_chan(self, name, c):
        if not isinstance(c, Channel):
            raise TernError(f"{name}() needs a channel, got {_type_name(c)}")

    def send(self, c, v):
        self._need_chan("send", c)
        if c.closed:
            raise TernError("send on a closed channel")
        v = copy_value(v)
        if c.waiters:
            self._make_ready(c.waiters.popleft(), ("msg", v))
        else:
            c.queue.append(v)
        self.maybe_yield()

    def close(self, c):
        self._need_chan("close", c)
        if c.closed:
            raise TernError("close of a closed channel")
        c.closed = True
        while c.waiters:
            self._make_ready(c.waiters.popleft(), ("closed",))
        self.maybe_yield()

    def recv(self, c):
        self._need_chan("recv", c)
        self.maybe_yield()
        if c.queue:
            return c.queue.popleft()
        if c.closed:
            raise TernError("recv on a closed channel")
        c.waiters.append(self.current)
        w = self._block()
        if w[0] == "closed":
            raise TernError("recv on a closed channel")
        return w[1]

    def try_recv(self, c):
        self._need_chan("try_recv", c)
        self.maybe_yield()
        if c.queue:
            return Recv(TRUE, c.queue.popleft())
        if c.closed:
            return Recv(FALSE)
        self.poll_yield()
        return Recv(UNKNOWN)

    def recv_timeout(self, c, ms):
        self._need_chan("recv_timeout", c)
        if type(ms) is not int:
            raise TernError(f"recv_timeout() needs an int timeout in milliseconds, got {_type_name(ms)}")
        self.maybe_yield()
        if c.queue:
            return Recv(TRUE, c.queue.popleft())
        if c.closed:
            return Recv(FALSE)
        if ms <= 0:
            self.poll_yield()
            return Recv(UNKNOWN)
        me = self.current
        c.waiters.append(me)
        me.deadline = self.now + ms
        self.timers.append(me)
        w = self._block()
        if w[0] == "timeout":
            c.waiters.remove(me)
            return Recv(UNKNOWN)
        return Recv(TRUE, w[1]) if w[0] == "msg" else Recv(FALSE)


def field(rec, name, pos):
    """r.ok / r.value of a Recv."""
    if name == "ok":
        return rec.ok
    if name == "value":
        if rec.ok is not TRUE:
            raise TernError(f"recv result has no value (ok is {rec.ok}); match on .ok first", pos)
        return rec.value
    raise TernError(f"recv result has no field {name!r}", pos)


def run_schedules(src, seeds=range(50), out_limit=None):
    """Run src under many random schedules; return {output text or error: [seeds]}.

    A program whose output depends on the interleaving gives more than one key."""
    from .interp import Interpreter
    results = {}
    for seed in seeds:
        out = []
        try:
            Interpreter(out=out.append, seed=seed).run(src)
            key = "".join(line + "\n" for line in out)
        except TernError as e:
            key = "".join(line + "\n" for line in out) + f"error: {e}\n"
        results.setdefault(key, []).append(seed)
    return results


__all__ = ["Channel", "Recv", "Task", "Scheduler", "copy_value", "field", "run_schedules", "Logic"]
