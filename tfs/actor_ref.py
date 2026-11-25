"""Integer reference for actor_control.tern ABI 1; not a production scheduler.

The production transition is a serialized trit-weight circuit. This deliberately
plain reference is used for differential testing of those weights and GPU replay.
Payload references address separate token buffers; it never parses a task or
executes a tool. Scheduling is bounded actor-id round robin, not act_rt's deque.
"""
from dataclasses import dataclass

import numpy as np

GLOBAL, NF = 8, 15
FREE, READY, WAITING, DONE, FAILED, CANCELLED, TOOLWAIT = range(7)
INIT, TOKEN, SPAWN, RECV, WAIT, ANSWER, CANCEL, CALL, RESULT, FAIL, YIELD, ACK = range(12)
FEED, APPEND = 12, 13
CONTINUE, ERROR = 14, 15
DISCOVER = 17
LATENT_WORK = 18
LIVE = {READY, WAITING, TOOLWAIT}


@dataclass(frozen=True)
class Config:
    actors: int = 8
    inbox: int = 8
    depth: int = 2
    context: int = 1024
    work: int = 4096
    calls: int = 32
    quantum: int = 8
    turns: int = 10000

    @property
    def stride(self):
        return NF + 3 * self.inbox

    @property
    def size(self):
        return GLOBAL + self.actors * self.stride

    def at(self, actor, field=0):
        return GLOBAL + actor * self.stride + field


def initial(cfg=Config()):
    return np.zeros(cfg.size, dtype=np.int64)


def transition(state, event, cfg=Config()):
    """Return next state + [error,dispatch,actor,arg,arglen,tool].

    dispatch: 1 model, 2 tool, 3 finished, 4 idle.
    pending per actor: 1 child id, 2 message span, 3 status, 4 tool return,
    5 error. Consumers acknowledge pending records with event ACK.
    """
    s = np.asarray(state, dtype=np.int64)
    if s.shape != (cfg.size,) or len(event) != 5:
        raise ValueError("actor ABI: state/event shape")
    kind, actor, arg, arglen, tool = map(int, event)
    out = s.copy()
    slots = s[GLOBAL:].reshape(cfg.actors, cfg.stride)
    rows = out[GLOBAL:].reshape(cfg.actors, cfg.stride)
    n, cursor, work, calls, turns, run, quantum, clock = map(int, s[:GLOBAL])
    init = kind == INIT and n == 0
    running = run == 0 and n > 0
    valid = 0 <= actor < n
    active = running and valid and actor == cursor and slots[actor, 0] == READY and kind in {
        TOKEN, SPAWN, RECV, WAIT, ANSWER, CANCEL, CALL, FAIL, YIELD, ACK, FEED, APPEND, CONTINUE, ERROR, DISCOVER, LATENT_WORK}
    result = running and valid and kind == RESULT and slots[actor, 0] == TOOLWAIT
    external_feed = running and valid and kind == FEED
    error = 0 if (init or active or result or external_feed) else 1
    if not (init or active or result or external_feed):
        dispatch = 3 if run else (4 if cursor == -1 else 1)
        return np.concatenate([s, np.array([error, dispatch, cursor, arg, arglen, tool])])

    def descendants(target):
        marked = set()
        for j in range(n):
            if j == target or int(slots[j, 1]) in marked:
                marked.add(j)
        return marked

    spawning = active and kind == SPAWN and n < cfg.actors and slots[actor, 2] < cfg.depth and 0 < arglen < cfg.context - 1
    finish = active and kind == ANSWER
    append_ok = not active or (arglen >= 0 and slots[actor, 3] + arglen <= cfg.context)
    feed_ok = not external_feed or (arglen >= 0 and slots[actor, 9] + arglen <= slots[actor, 3])
    context_fail = active and ((kind == TOKEN and slots[actor, 3] >= cfg.context) or (kind == APPEND and not append_ok))
    budget = active and kind in {TOKEN, LATENT_WORK} and work >= cfg.work
    token = active and kind == TOKEN and not context_fail and not budget
    latent_work = active and kind == LATENT_WORK and not budget
    failing = active and (kind == FAIL or context_fail)
    call = active and kind == CALL and calls < cfg.calls
    cancel = active and kind == CANCEL and 0 <= arg < n and slots[arg, 1] == actor
    if active and kind == SPAWN and not spawning:
        error = 2
    if active and kind == CALL and not call:
        error = 3
    if active and kind == CANCEL and not cancel:
        error = 4
    if context_fail:
        error = 5
    if external_feed and not feed_ok:
        error = 6
    if active and kind == ERROR:
        error = arg
    if init:
        rows[0] = 0
        rows[0, :6] = [READY, -1, 0, arglen + 1, arg, arglen]
        out[0:2] = [1, 0]
    if token:
        rows[actor, 3] += 1
    if token or latent_work:
        out[2] += 1
    if active and kind == APPEND and append_ok:
        rows[actor, 3] += arglen
    if external_feed and feed_ok:
        rows[actor, 9] += arglen
    if spawning:
        rows[n] = 0
        rows[n, :6] = [READY, actor, slots[actor, 2] + 1, arglen + 1, arg, arglen]
        out[0] += 1
        rows[actor, 10:12] = [1, n]
    if finish:
        rows[actor, 0] = DONE
        rows[actor, 6:8] = [arg, arglen]
    if failing:
        rows[actor, 0] = FAILED
    killed = (descendants(actor) - {actor}) if finish or failing else set()
    if cancel:
        killed |= descendants(arg)
        rows[actor, 10:13] = [4, 0, 0]
    for j in killed:
        if slots[j, 0] in LIVE:
            rows[j, 0] = CANCELLED
    if call:
        rows[actor, 0] = TOOLWAIT
        out[3] += 1
    if result:
        rows[actor, 0] = READY
        rows[actor, 10:13] = [4, arg, arglen]
    if active and kind == ACK:
        rows[actor, 10] = 0
    if active and kind == DISCOVER:
        rows[actor, 10:12] = [6, slots[actor, 14]]
        rows[actor, 14] = (int(slots[actor, 14]) + 1) % max(arg, 1)

    if finish and slots[actor, 1] >= 0:
        parent = int(slots[actor, 1])
        if slots[parent, 0] in LIVE:
            count = int(slots[parent, 8])
            if count < cfg.inbox:
                rows[parent, NF + 3 * count:NF + 3 * count + 3] = [actor, arg, arglen]
                rows[parent, 8] += 1
            if slots[parent, 0] == WAITING:
                rows[parent, 0] = READY
                count = int(rows[parent, 8])
                if count:
                    frm, ref, length = rows[parent, NF:NF + 3].copy()
                    rows[parent, 10:14] = [2, ref, length, frm]
                    rows[parent, NF:NF + 3 * (cfg.inbox - 1)] = rows[parent, NF + 3:NF + 3 * cfg.inbox].copy()
                    rows[parent, NF + 3 * (cfg.inbox - 1):] = 0
                    rows[parent, 8] -= 1
    if active and kind in (RECV, WAIT):
        count = int(slots[actor, 8])
        if count:
            frm, ref, length = slots[actor, NF:NF + 3]
            rows[actor, 10:14] = [2, ref, length, frm]
            rows[actor, NF:NF + 3 * (cfg.inbox - 1)] = slots[actor, NF + 3:NF + 3 * cfg.inbox]
            rows[actor, NF + 3 * (cfg.inbox - 1):] = 0
            rows[actor, 8] -= 1
        elif kind == WAIT and any(slots[j, 1] == actor and slots[j, 0] in LIVE for j in range(n)):
            rows[actor, 0] = WAITING
        else:
            rows[actor, 10] = 3
    if (active or external_feed) and error:
        rows[actor, 10:12] = [5, error]

    q = quantum + int(token or latent_work)
    rotate = (active and kind == YIELD) or q >= cfg.quantum or not (0 <= cursor < cfg.actors and rows[cursor, 0] == READY)
    if active or result:
        chosen = -1
        for offset in range(cfg.actors + 1):
            pos = cursor + offset
            if pos >= cfg.actors:
                pos -= cfg.actors
            if 0 <= pos < cfg.actors and rows[pos, 0] == READY and (not rotate or offset > 0):
                chosen = pos
                break
        out[1] = chosen
        out[4] += int(rotate)
    if active or result or external_feed:
        out[7] += 1
    out[6] = 0 if rotate else q
    if running and (budget or out[4] > cfg.turns):
        out[5] = 2
    if finish and actor == 0:
        out[5] = 1
    if failing and actor == 0:
        out[5] = 3
    if running and out[5] == 0 and out[1] == -1 and not np.any(rows[:, 0] == TOOLWAIT):
        out[5] = 4
    if out[5]:
        for j in range(cfg.actors):
            if rows[j, 0] in LIVE:
                rows[j, 0] = CANCELLED
        out[1], out[6] = -1, 0
    dispatch = 3 if out[5] else (2 if call else (4 if out[1] == -1 else 1))
    selected = actor if call else int(out[1])
    return np.concatenate([out, np.array([error, dispatch, selected, arg, arglen, tool])])
