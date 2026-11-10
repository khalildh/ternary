"""Stream actor and self-ask teacher trajectories into the existing masked corpus format."""
import argparse
import hashlib
from itertools import permutations
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from tokenizers import Tokenizer

from . import act, actor_ref as R, actor_v2, ask, ask_rt, ask_sft, calc, data, msg
from .actor_curriculum import Oracle
from .native import file_sha256
from .native_dataset import describe
from .task_fuzz import evaluate, fingerprint, ref

TRAIN = ('delegate', 'nested', 'pipeline', 'fan_in', 'cancel_join', 'poll_join',
         'self_ask_chain', 'self_ask_compare', 'self_ask_nested',
         'msg_ask', 'msg_get', 'msg_put_get', 'msg_list')
VALID = TRAIN
TEST = ('three_way_join', 'nested_pipeline', 'self_ask_three_hop', 'self_ask_refusal', 'msg_timeout', 'msg_denied')
ACTOR_ACTIONS = {'spawn': R.SPAWN, 'recv': R.RECV, 'wait': R.WAIT, 'answer': R.ANSWER, 'cancel': R.CANCEL}


def label(family):
    if family.startswith('self_ask_'):
        return 'ask'
    if family.startswith('msg_'):
        return 'msg'
    return 'actor'


def _need(ok, why):
    if not ok:
        raise ValueError(why)


class ActorReplay:
    """Offline legal-subset reference. Each token traverses the reference scheduler.

    The corpus also checks one trajectory per actor family against the exported
    actor system, reply/bootstrap graphs and full composite tool specification.
    """
    def __init__(self, layout, calculator):
        self.layout, self.calculator = layout, calculator
        self.cfg = R.Config(actors=layout.actors, inbox=layout.inbox)

    def run(self, prompt, programs):
        cfg, layout = self.cfg, self.layout
        framing = layout.framing
        ids = [[0, *prompt]] + [[] for _ in range(cfg.actors - 1)]
        labels = [[0] * len(ids[0])] + [[] for _ in range(cfg.actors - 1)]
        parser = [act.Parser(framing) for _ in range(cfg.actors)]
        tools = [calc.Spec(self.calculator) for _ in range(cfg.actors)]
        forced = [None] * cfg.actors
        cursors = [0] * len(programs)
        state = R.transition(R.initial(cfg), [R.INIT, 0, 0, len(prompt), 0], cfg)[:cfg.size]
        trace, events = [], []

        def event(kind, actor, arg=0, length=0):
            nonlocal state
            result = R.transition(state, [kind, actor, arg, length, 0], cfg)
            _need(result[cfg.size] == 0, f'actor event {kind} refused')
            state = result[:cfg.size]

        def span(pointer, length):
            owner, start = divmod(int(pointer), cfg.context)
            _need(0 <= owner < len(ids) and 0 <= length <= len(ids[owner]) - start, 'actor span bounds')
            return ids[owner][start:start+length]

        for _ in range(cfg.work):
            actor = int(state[1])
            _need(0 <= actor < len(programs), 'teacher has no program for selected actor')
            base = cfg.at(actor)
            stream, mask = ids[actor], labels[actor]
            if not stream:
                task = span(state[base+4], int(state[base+5]))
                stream.extend([0, *task]);mask.extend([0] * len(stream))
            pending, source, length, sender = map(int, state[base+10:base+14])
            if pending:
                if pending == 1:
                    reply = [framing.CHILD, layout.handle(source), framing.END]
                elif pending == 2:
                    payload = span(source, length)
                    reply = [framing.MSG, layout.handle(sender), framing.SEP, *payload, framing.END]
                    events.append(dict(action='message', actor=actor, sender=sender, payload=payload))
                elif pending == 3:
                    child_states = [int(state[cfg.at(j)]) for j in range(int(state[0])) if state[cfg.at(j,1)] == actor]
                    counts = [sum(x in R.LIVE for x in child_states), child_states.count(R.DONE),
                              sum(x in (R.FAILED,R.CANCELLED) for x in child_states), int(state[base+8])]
                    reply = [framing.STATUS, *map(layout.count, counts), framing.END]
                    events.append(dict(action='inbox_status', actor=actor, counts=counts))
                elif pending == 4:
                    reply = [framing.RET, *span(source, length), framing.END]
                else:
                    raise ValueError(f'unsupported teacher reply state {pending}')
                event(R.APPEND, actor, length=len(reply));event(R.ACK, actor)
                stream.extend(reply);mask.extend([0] * len(reply))
            position = int(state[base+9])
            if position == 0:
                tools[actor].feed(0)
            if len(stream) > position:
                event(R.FEED, actor, length=len(stream)-position)
            force = forced[actor] is not None
            if force:
                token = int(forced[actor])
            else:
                _need(cursors[actor] < len(programs[actor]), 'actor teacher program exhausted')
                token = programs[actor][cursors[actor]]
                cursors[actor] += 1
            p = parser[actor]
            role = int(force or (not p.inside and token < layout.v0))
            label = 0 if force else (2 if p.kind == 'answer' and token != framing.END else 1)
            action = None if force else p.feed(token)
            if role:
                forced[actor] = tools[actor].feed(token)
            quantum = int(state[6])
            state[6] = -1
            event(R.TOKEN, actor)
            state[6] = quantum + 1
            stream.append(token);mask.append(label)
            if action is None:
                event(R.CONTINUE, actor)
            else:
                _need(action.kind in ACTOR_ACTIONS, f'actor action {action.kind} outside teacher subset')
                payload = action.fields[0] if action.fields else []
                start = actor*cfg.context + len(stream)-len(payload)-1
                kind = ACTOR_ACTIONS[action.kind]
                destination = int(state[0]) if kind == R.SPAWN else None
                if kind == R.CANCEL:
                    _need(len(payload)==1, 'cancel needs a single child handle')
                    destination = payload[0]-layout.handle_lo
                    start = destination
                if kind in (R.WAIT, R.RECV):
                    start = 0
                event(kind, actor, start, len(payload))
                events.append(dict(action=action.kind, actor=actor, child=destination, payload=payload,
                                   blocked=bool(kind == R.WAIT and state[base] == R.WAITING)))
            trace.append([actor, token, int(force), role, 0, int(state[5]), int(state[1])])
            if state[5]:
                break
            event(R.FEED, actor, length=1)
        _need(state[5] == 1 and all(i == len(p) for i,p in zip(cursors,programs)), 'actor episode did not finish its teacher tape')
        owners = [i for i, mask in enumerate(labels) if any(mask)]
        documents = [(ids[i], labels[i]) for i in owners]
        return documents, np.asarray(trace, np.int64), events, span(state[14], int(state[15])), owners


def actor_task(layout, lay, enc, rng, family):
    framing = layout.framing
    width = 3 if family == 'three_way_join' else 2
    ops = []
    for _ in range(width):
        a,b = map(int,rng.integers(101,99999,2))
        op = str(rng.choice(['add','sub','mul']))
        if op == 'sub': a,b = max(a,b),min(a,b)
        if op == 'mul': a,b = a%4000+1,b%4000+1
        ops.append((a,op,b))
    nodes = [dict(id=f'part{i}', skill='calc', op=op, args=[a,b]) for i,(a,op,b) in enumerate(ops)]
    combine = 'sub' if family == 'pipeline' else 'add'
    if combine == 'sub':
        nodes[1] = dict(id='part1', skill='calc',op='sub',args=[ref('part0'),ops[1][2]%97])
        result_id = 'part1'
    else:
        nodes.append(dict(id='join',skill='calc',op='add',args=[ref('part0'),ref('part1')]))
        result_id = 'join'
        if width == 3:
            nodes.append(dict(id='join_all',skill='calc',op='add',args=[ref('join'),ref('part2')]))
            result_id = 'join_all'
    if family == 'nested_pipeline':
        nodes.append(dict(id='final',skill='calc',op='add',args=[ref('join'),ops[1][2]%97]))
        result_id = 'final'
    task = dict(nodes=nodes,result=result_id)
    selection = dict(candidates=1, selection='fixed dependency-preserving schedule', optimality_proven=False)
    values = evaluate(task)
    def finish(value):
        return [framing.ANSWER,*enc(str(value)),framing.END]
    def spawn(text):
        body = enc(text)
        _need(0 < len(body) <= 64, 'actor task too long')
        return [framing.SPAWN,*body,framing.END]
    prompts = [f'Use the calculator to compute {a} {op} {b}. Return only the result.' for a,op,b in ops]
    worker = [lay.call(a,op,b)+finish(values[f'part{i}']) for i,(a,op,b) in enumerate(ops)]
    root_join = lay.call(values['part0'],'add',values['part1'])
    if width == 3:root_join += lay.call(values['join'],'add',values['part2'])
    if family == 'pipeline':
        c = nodes[1]['args'][1]
        second = f'Use the calculator to subtract {c} from {values["part0"]}. Return only the result.'
        question = f'Delegate {ops[0][0]} {ops[0][1]} {ops[0][2]}, wait for its result, then give another worker that result minus {c}. Join the second reply.'
        programs = [spawn(prompts[0])+[framing.WAIT]+spawn(second)+[framing.WAIT]+finish(values[result_id]),
                    worker[0],lay.call(values['part0'],'sub',c)+finish(values[result_id])]
    elif family in ('nested','nested_pipeline'):
        a,op,b = ops[1]
        child_task = f'Delegate {ops[0][0]} {ops[0][1]} {ops[0][2]} to a helper and wait. Compute {a} {op} {b}, then add both results.'
        question = f'Delegate the whole job to a worker. Its helper computes {ops[0][0]} {ops[0][1]} {ops[0][2]}; the worker computes {a} {op} {b} and adds both results. Wait for the worker.'
        root = spawn(child_task)+[framing.WAIT]
        programs = [root+finish(values[result_id]),
                    spawn(prompts[0])+[framing.WAIT]+lay.call(a,op,b)+root_join+finish(values['join']),worker[0]]
        if family == 'nested_pipeline':
            c = nodes[-1]['args'][1]
            question += f' Then delegate adding {c} to that joined value and wait for the final reply.'
            second = f'Add {c} to {values["join"]}. Return only the result.'
            programs[0] = root+spawn(second)+[framing.WAIT]+finish(values['final'])
            programs.append(lay.call(values['join'],'add',c)+finish(values['final']))
    else:
        descriptions = ', '.join(f'{a} {op} {b}' for a,op,b in ops)
        question = f'Add the results of {descriptions}. '
        if family in ('fan_in','three_way_join'):
            question += 'Spawn all workers, then join their distinct replies.'
            spawns = [spawn(p) for p in prompts]
            def schedule_bound(order):
                release = longest = 0
                for i in order:
                    release += len(spawns[i])
                    longest = max(longest,release+len(worker[i]))
                return longest
            candidates = list(permutations(range(width)))
            order = min(candidates,key=lambda x:(schedule_bound(x),x))
            parent = sum((spawns[i] for i in order), []) + [framing.WAIT] * width
            programs = [parent+root_join+finish(values[result_id]), *(worker[i] for i in order)]
            selection = dict(candidates=len(candidates),selection='enumerated spawn permutations',
                             cost_proxy='max cumulative spawn tokens plus private teacher tokens',
                             selected_order=order,selected_proxy=schedule_bound(order),
                             original_proxy=schedule_bound(tuple(range(width))),optimality_proven=True,
                             optimality_scope='enumerated candidates under static proxy only')
        else:
            question += 'Delegate the first part, wait for its reply, and calculate the second part yourself.'
            pre, unused = [], []
            if family == 'cancel_join':
                question = 'Create and cancel an unused scratch child first. ' + question
                pre = spawn('.')+[framing.CANCEL,layout.handle(1),framing.END]
                _need(len(pre)<=8, 'cancel setup must fit one quantum')
                unused = [[]]
            if family == 'poll_join':
                question = 'Check the inbox before spawning and again after joining. ' + question
                pre = [framing.RECV]
            post = [framing.RECV] if family == 'poll_join' else []
            programs = [pre+spawn(prompts[0])+[framing.WAIT]+post+lay.call(*ops[1])+root_join+finish(values[result_id]),
                        *unused,worker[0]]
    return question, programs, task, values[result_id], selection


def ask_task(lay, tm, enc, rng, family):
    # Every child receives its own task data. The caller's reply pages are the
    # child's exact generated span under the existing ask copy/quote rules.
    key, first, second, third, decoy = map(int, rng.integers(1000,99999,5))
    if len({first,second,third,decoy}) != 4:
        raise ValueError('ask records require distinct values')
    lookup = lambda a,b: dict(question=f'{a} maps to {b}. Look up {a}.',
                              value=b, children=[])
    first_child, second_child = lookup(key,first),lookup(first,second)
    question = f'Resolve {key}→{first}→{second} by asking about each link.'
    root = dict(question=question,value=second,children=[first_child,second_child])
    edges = [['first_lookup','second_lookup']]
    if family == 'self_ask_compare':
        question = f'Look up {key} and {decoy} using separate self-questions. The table maps them to {first} and {second} respectively. Return the larger value.'
        root = dict(question=question,value=max(first,second),children=[first_child,lookup(decoy,second)])
        edges = [['first_lookup','compare'],['second_lookup','compare']]
    elif family == 'self_ask_nested':
        root = dict(question=f'Ask a fresh helper to resolve the whole chain {key} to {first} to {second}. The helper should ask itself for the intermediate lookups. Return the helper result.',
                    value=second,children=[root])
        edges = [['helper','first_lookup'],['first_lookup','second_lookup'],['second_lookup','return']]
    elif family == 'self_ask_three_hop':
        root = dict(question=f'The route is {key} to {first} to {second} to {third}. Ask yourself once per link, in dependency order. Return the final number.',
                    value=third,children=[first_child,second_child,lookup(second,third)])
        edges = [['first_lookup','second_lookup'],['second_lookup','third_lookup']]
    elif family == 'self_ask_refusal':
        root = dict(question=f'Ask a helper to look up {key}. If asking fails, use the supplied table entry {key} to {first} directly.',
                    value=first,children=[first_child])
        edges = [['ask_refusal','fallback']]
    budget = ask_rt.Budget(calls=0 if family == 'self_ask_refusal' else 4,tokens=512)
    docs, events = [], []

    def visit(node, depth, parent):
        actor = len(docs);docs.append(None)
        query = enc(node['question'])
        _need(0 < len(query) <= ask.QMAX and depth <= lay.D, 'ask query/depth outside reference bounds')
        _need(not any(t in tm.values() or lay.block(t) for t in query), 'ask query contains control tokens')
        plans = []
        for child in node['children']:
            child_query = enc(child['question'])
            tag = depth + 1
            _need(tag <= lay.D, 'ask teacher exceeds depth')
            started = budget.take_call()
            if started:
                child_id, page = visit(child, tag, actor)
            else:
                child_id,page = None,[lay.FAIL]
            plans.append((child_query, tag, page))
            events.append(dict(action='self_ask', actor=actor, parent=parent, child=child_id, depth=tag,
                               prompt=child['question'], query=child_query, page=page, status='returned' if started else 'budget_refusal'))
        next_page = 0
        def page_for(prompt, tag):
            nonlocal next_page
            _need(next_page < len(plans), 'ask spec requested unplanned page')
            expected_prompt, expected_tag, result = plans[next_page]
            _need((prompt,tag)==(expected_prompt,expected_tag), 'ask reply attached to wrong query/depth')
            next_page += 1
            return result
        spec = ask.Spec(lay,page_for)
        header, labels = ask_sft.conv(lay,tm,depth,query,[],[])
        header.pop();labels.pop()  # append termination after the supplied reply
        for token in header:
            _need(spec.feed(token) is None, 'ask context unexpectedly forced a token')
        reply, mask = [], []
        def propose(tokens, label):
            for token in tokens:
                if depth:
                    _need(budget.take_token(), 'ask reply exceeds shared work budget')
                reply.append(token);mask.append(label)
                forced = spec.feed(token)
                while forced is not None:
                    _need(len(reply)<512, 'ask copy exceeded reply bound')
                    reply.append(forced);mask.append(0)
                    forced = spec.feed(forced)
        for child_query, tag, _ in plans:
            propose(lay.call(child_query,tag),1)
        propose(enc(str(node['value'])),2)
        _need(next_page == len(plans) and len(reply) <= (128 if depth else 512), 'ask pages or reply budget differ')
        docs[actor] = (header + reply + [tm['end']],labels + mask + [1])
        # Asker's default projection drops the low-depth answer delimiters.
        drop = set(lay.CTX.values()) | {lay.EOT} | {lay.ANS[t] for t in lay.ANS if t<=depth} | {lay.DONE[t] for t in lay.DONE if t<=depth}
        return actor,[token for token in reply if token not in drop]

    visit(root,0,None)
    _need(all(d is not None for d in docs), 'unwritten ask context')
    task = dict(lookup_rows=[(key,first),(first,second),(second,third),(decoy,second)],dependencies=edges,
                policy='same-model fresh conversations')
    return root['question'],docs,events,task,root['value']


def msg_task(lay, tm, enc, rng, family):
    """Run the message framing/copy spec with an explicit simulated peer store."""
    sender, peer = map(int, rng.choice(lay.P, 2, replace=False))
    key = int(rng.integers(100000, 999999))
    value = int(rng.integers(100000, 99999999))
    path, fact = enc(f'note{key}'), enc(str(value))
    _need(0 < len(path) <= min(msg.PMAX, lay.put_pmax), 'message path outside shared protocol bounds')
    command = family.removeprefix('msg_')
    permitted = [] if command == 'denied' else [peer]
    store = {} if command == 'put_get' else {tuple(path): fact}
    docs, events, plans = [], [], []
    if command in ('ask', 'timeout', 'denied'):
        question = f'Ask agent {peer} for the value of note{key}.'
        query_text = f'What is note{key}?'
        query = enc(query_text)
        if command == 'ask':
            # Received peer context gets the fact as private conditioning.
            peer_head = [*lay.head(1, sender), *enc(f'Private record note{key} = {value}.'),
                         tm['user'], *query, tm['end'], tm['assistant']]
            docs.append((peer_head + fact + [tm['end']], [0] * len(peer_head) + [2] * len(fact) + [1]))
            answer = str(value)
        else:
            answer = f'Agent {peer} ' + ('timed out.' if command == 'timeout' else 'is unavailable.')
        plans.append(('ask', query, None))
    elif command == 'get':
        question = f'Look up note{key} at agent {peer} and report its value.'
        answer = str(value)
        plans.append(('get', path, None))
    elif command == 'put_get':
        question = f'Store {value} as note{key} at agent {peer}, then read it back.'
        answer = str(value)
        plans.extend([('put', path, fact), ('get', path, None)])
    elif command == 'list':
        # Keep two stable entries and let the answer name the requested one.
        other = enc(f'other{value}')
        store[tuple(other)] = enc(str(key))
        question = f'List the files of agent {peer} and report the name of the note whose identifier is {key}.'
        answer = f'note{key}'
        plans.append(('list', [], None))
    else:
        raise ValueError(f'unknown message family {family}')

    seen_pages = 0
    def page(to, kind, body):
        nonlocal seen_pages
        expected_kind, expected_body, expected_text = plans[seen_pages]
        expected = expected_body if expected_text is None else [*expected_body, lay.TEXT, *expected_text]
        _need((to, kind, body) == (peer, expected_kind, expected), 'message reply correlated to wrong request')
        seen_pages += 1
        if kind == 'ask':
            reply = lay.fail('timeout') if command == 'timeout' else [lay.ACK, *lay.content(fact)]
        elif kind == 'put':
            name, content = msg.split_put(lay, body)
            store[tuple(name)] = content
            reply = [lay.ACK]
        elif kind == 'get':
            data = store.get(tuple(body))
            reply = [lay.ACK, *(data if data is not None else [lay.NONE])]
        else:
            reply = [lay.ACK]
            for i, name in enumerate(store):
                if i:
                    reply.append(lay.SEP)
                reply.extend(name)
        return reply

    spec = msg.Spec(lay, permitted, page)
    head = [0, tm['user'], *enc(question), tm['end'], tm['assistant']]
    ids, masks = list(head), [0] * len(head)
    for token in head:
        _need(spec.feed(token) is None, 'message prompt triggered control')
    for index, (kind, body, content) in enumerate(plans):
        forced_tokens = []
        call = lay.call(peer, kind, body, content)
        for token in call:
            ids.append(token);masks.append(1)
            nxt = spec.feed(token)
            while nxt is not None:
                _need(len(forced_tokens) < msg.PAGEMAX + 2, 'message copy bound exceeded')
                ids.append(nxt);masks.append(0);forced_tokens.append(nxt)
                nxt = spec.feed(nxt)
        _need(forced_tokens[0] == (lay.DENY if command == 'denied' else lay.ANS), 'message decision differs')
        _need(command == 'denied' or forced_tokens[-1] == lay.DONE, 'message copy failed to terminate')
        if kind == 'get' or command == 'ask':
            _need(forced_tokens[2:-1] == fact, 'message fact differs from requested record')
        events.append(dict(action='msg_'+kind, actor=0, sender=sender, peer=peer, request_id=index+1,
                           reply_to=index+1, args=body, response=forced_tokens,
                           status=command if command in ('timeout','denied') else 'returned'))
    _need(seen_pages == (0 if command == 'denied' else len(plans)), 'message provider dispatch count differs')
    tail = enc(answer)
    for token in tail:
        _need(spec.feed(token) is None, 'message answer triggered control')
    docs.insert(0, (ids + tail + [tm['end']], masks + [2] * len(tail) + [1]))
    task = dict(sender=sender,peer=peer,key=key,value=value,policy='simulated peer store',
                dependencies=[['write','readback']] if command=='put_get' else [])
    return question, docs, events, task, answer


def critical_path(task):
    if 'nodes' in task:
        depths = {}
        for node in task['nodes']:
            parents = [depths[x['ref']] for x in node['args'] if isinstance(x,dict)]
            depths[node['id']] = 1 + max(parents,default=0)
        return depths[task['result']]
    depths = {}
    for src,dst in task['dependencies']:
        depths[dst] = max(depths.get(dst,1),1+depths.get(src,1))
    return max(depths.values(),default=1)


def build(step, artifacts, out, *, train=12000, valid=450, test=450, seed=120194, parity=True):
    step, artifacts, out = map(Path,(step,artifacts,out))
    _need(min(train,valid,test)>0 and max(train,valid,test)<=100000,'bounded positive split sizes required')
    _need(not out.exists(), 'preserve existing corpus; choose a fresh directory')
    layout = actor_v2.layout_of(step)
    ts = describe(step)
    calculator, asker, messenger = (ts.get(k).lay for k in ('calc','ask','msg'))
    tok_path = step/'tokenizer.json';tok = Tokenizer.from_file(str(tok_path))
    template = ask_rt.chat_ids(tok)
    enc = lambda text:tok.encode(text,add_special_tokens=False).ids
    tok_sha = file_sha256(tok_path)
    vocab = json.loads((step/'actor_v2.json').read_text())['checkpoint_v']
    pads = np.load(step/'padding.npy')
    _need(all(tok.token_to_id(t)==layout.v0+i for i,t in enumerate(layout.tokens())), 'actor tokenizer IDs differ')
    _need(all(tok.token_to_id(t)==asker.lo+i for i,t in enumerate(asker.tokens())), 'ask tokenizer IDs differ')
    _need(all(tok.token_to_id(t)==messenger.lo+i for i,t in enumerate(messenger.tokens())), 'message tokenizer IDs differ')
    oracle = ActorReplay(layout,calculator)
    wires = Oracle(artifacts,ts) if parity else None
    native_meta = json.loads((artifacts/'native_actor.json').read_text())
    _need(native_meta['layout']['tokens']==layout.tokens(),'native actor artifact schema differs')
    out.mkdir(parents=True)
    shutil.copyfile(tok_path,out/'tokenizer.json')
    seen, seen_docs, checked, stats = set(),set(),set(),{}
    with (out/'episodes.jsonl').open('w') as rows, (out/'contexts.jsonl').open('w') as flat:
        for split, count, families, generator_seed in zip(('train','valid','test'),(train,valid,test),(TRAIN,VALID,TEST),np.random.SeedSequence(seed).spawn(3)):
            rng=np.random.default_rng(generator_seed)
            counts, coverage, classes = Counter(),Counter(),Counter()
            offset=0
            with (out/(split+'.bin')).open('wb') as token_file,(out/(split+'.mask.bin')).open('wb') as mask_file,(out/(split+'.targets.bin')).open('wb') as target_file:
                groups = tuple(tuple(f for f in families if label(f)==kind) for kind in ('actor','ask','msg'))
                for j in range(count):
                    group = groups[j%len(groups)]
                    family=group[(j//len(groups))%len(group)]
                    for _ in range(16):
                        selection = dict(candidates=1,selection='fixed dependency-preserving schedule',optimality_proven=False)
                        if family.startswith('self_ask'):
                            try:question, docs, events, task, answer = ask_task(asker,template,enc,rng,family)
                            except ValueError as error:
                                if str(error)=='ask records require distinct values':continue
                                raise
                            trace_sha = fingerprint(events)
                            owners = range(len(docs))
                        elif family.startswith('msg_'):
                            question, docs, events, task, answer = msg_task(messenger,template,enc,rng,family)
                            trace_sha = fingerprint(events)
                            owners = range(len(docs))
                        else:
                            question, programs, task, answer, selection = actor_task(layout,calculator,enc,rng,family)
                            prompt = [template['user'],*enc(question),template['end'],template['assistant']]
                            docs, trace, events, delivered, owners = oracle.run(prompt,programs)
                            _need(delivered==enc(str(answer)), 'root actor answer differs from independent DAG result')
                            trace_sha = fingerprint(trace.tolist())
                            if wires and family not in checked:
                                exact_docs, exact_trace, *_ = wires.run(prompt,programs)
                                _need(exact_docs==[(ids,[int(x!=0) for x in label]) for ids,label in docs], 'reference actor documents differ from wire replay')
                                np.testing.assert_array_equal(trace,exact_trace)
                                checked.add(family)
                        identity=fingerprint(dict(family=family,task=task))
                        digests = [hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest() for ids,_ in docs]
                        if identity not in seen and len(set(digests))==len(digests) and seen_docs.isdisjoint(digests):break
                    else:raise ValueError('unique task generation exhausted')
                    seen.add(identity)
                    seen_docs.update(digests)
                    contexts=[]
                    for context_id,(ids,targets),digest in zip(owners,docs,digests):
                        _need(ids[0]==0 and 0 not in ids[1:] and targets[0]==0 and len(ids)==len(targets) and len(ids)<=1024,'invalid private context/mask')
                        token=np.asarray(ids,dtype=np.uint32);labels=np.asarray(targets,dtype=np.uint8)
                        token.tofile(token_file);labels.tofile(target_file);(labels!=0).astype(np.uint8).tofile(mask_file)
                        contexts.append(dict(context=context_id,offset=offset,length=len(ids),sha256=digest,
                            actions=int((labels==1).sum()),answers=int((labels==2).sum())))
                        flat.write(json.dumps(dict(id=f'{identity}:{context_id}',owner=identity,split=split,family=family,
                            actor_id=context_id,span=[offset,offset+len(ids)],document_sha256=digest),separators=(',',':'))+'\n')
                        classes.update(map(int,labels));offset+=len(ids)
                    counts[family]+=1;coverage.update(event['action'] for event in events)
                    decision=sum(c['actions'] for c in contexts);answer_tokens=sum(c['answers'] for c in contexts)
                    calls = (sum(event['status']=='returned' for event in events) if 'nodes' not in task else len(task['nodes']))
                    row=dict(id=identity,split=split,family=family,skill=label(family),prompt=question,teacher_actions=events,result=answer,
                        task=task,trace_sha256=trace_sha,documents=[c['sha256'] for c in contexts],contexts=contexts,
                        coverage=sorted({e['action'] for e in events}),
                        cost=dict(model_decisions=decision,model_answer_tokens=answer_tokens,model_tokens=decision+answer_tokens,
                            calls=calls,attempted_calls=(len(events) if 'nodes' not in task else calls),
                            context_tokens=sum(c['length'] for c in contexts),dependency_critical_path=critical_path(task),
                            **selection))
                    rows.write(json.dumps(row,separators=(',',':'))+'\n')
                    if (j+1)%1000==0:print(json.dumps(dict(split=split,scenarios=j+1,tokens=offset)),flush=True)
            stats[split]=dict(scenarios=count,tokens=offset,families=dict(counts),coverage=dict(coverage),targets=dict(classes))
    meta=actor_v2.provenance(layout,graph_hash=native_meta['graph_sha256'],descriptor_hash=native_meta['descriptor_sha256'],
                             tokenizer_hash=tok_sha,backend='offline executable actor and self-ask references')
    meta.update(kind='actor-self-ask-curriculum-v1',dtype='uint32',token_files=[s+'.bin' for s in stats],stats=stats,
                actor_action_source='teacher curriculum',self_ask_protocol='legacy same-model fresh context and exact ask.Spec copy',
                external_message_ask='simulated peer reference fixture, no live provider',latent_phase_capture=False,seed=seed,actor_wire_parity_families=sorted(checked),
                wire_artifact_tokenizer_sha256=native_meta['tokenizer_sha256'],
                target_classes={'0':'conditioning, runtime or forced','1':'model decisions and arguments','2':'model answer text'},
                splits={'train_valid':'disjoint semantic instances','test':'six structurally held-out families'})
    data.write_meta(out,meta)
    manifest = data.validate_dataset(out,vocab,padding=pads,provenance=meta,splits=('train','valid','test'))
    for split, info in manifest['splits'].items():
        _need(info['repeated_documents']==0 and not info['overlaps_with'],'duplicate context documents in corpus')
        info['target_classes_sha256']=file_sha256(out/(split+'.targets.bin'))
    manifest['episodes_sha256']=file_sha256(out/'episodes.jsonl')
    manifest['contexts_sha256']=file_sha256(out/'contexts.jsonl')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step');p.add_argument('artifacts');p.add_argument('out')
    p.add_argument('--train',type=int,default=12000);p.add_argument('--valid',type=int,default=450);p.add_argument('--test',type=int,default=450)
    p.add_argument('--seed',type=int,default=120194);p.add_argument('--skip-wire-parity',action='store_true')
    a=p.parse_args()
    result=build(a.step,a.artifacts,a.out,train=a.train,valid=a.valid,test=a.test,seed=a.seed,parity=not a.skip_wire_parity)
    print(json.dumps(dict(splits=result['splits'],episodes_sha256=result['episodes_sha256']),indent=2))


if __name__=='__main__':main()
