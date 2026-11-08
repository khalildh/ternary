import numpy as np
import pytest

from tfs.actor_artifact import WireGraph
from tfs.native_router import compile_router

CAPS=[0,1,2,3,1]
AVAILABLE=[1,1,1,0]
N,C=4,5
READERS=np.zeros((N,C),np.int64)
READERS[1,2]=1
READERS[0,4]=1


@pytest.fixture(scope='module')
def router(tmp_path_factory):
    path=tmp_path_factory.mktemp('route')
    features=np.array([[-1,-1,0,-1],[0,0,0,-1],[1,-1,0,-1],[3,0,0,-1],[-1,-1,1,-1]],np.int64)
    manifest=compile_router(path,CAPS,AVAILABLE,features,boundary_map=READERS)
    graph=WireGraph(path/'wire')
    # Reference evaluation supplies the same immutable embeddings explicitly;
    # production init obtains these wires from route.npy, not a Python callback.
    graph.inputs=np.concatenate([graph.inputs,np.load(path/'wire/feature_w.npy')])
    return graph,manifest


def reference(state,role,outer,start,op,reserved,grants,tickets,left,source,token=0,boundary=-1):
    owner,mode,ticket,forcecap,forcecomp=state
    active=owner>=0
    model=role==0 and forcecap<0
    adapter=role==5
    known=0<=start<N
    request=bool(outer and model and not active and known)
    starting=bool(not active and known and grants[start] and AVAILABLE[start] and
                  0<=tickets[start]<=0xffffffff and (model or adapter) and outer)
    adapterfield=bool(adapter and active and grants[owner] and tickets[owner]==ticket and forcecap<0)
    forcing=bool(role==1 and active and owner==forcecap and forcecomp>=0)
    field=bool(active and (model or adapterfield or forcing))
    selected=start if starting else owner if field and outer else -1
    current=owner if active else start if starting else -1
    plain=bool(token==0 and outer and model and not active and not known and not reserved)
    actor=int(model and not active and (not outer or (not known and not reserved)))
    update=int(outer and (model or adapterfield or forcing or starting))
    fronts=[int(AVAILABLE[i] and (selected==i or plain)) for i in range(N)]
    closing=bool(mode==1 and selected>=0 and boundary==selected and (model or adapterfield))
    clocks=[int((fronts[cap] or (AVAILABLE[cap] and
                 ((outer and forcing and source[j]) or (closing and READERS[selected,j])))) and left[cap]>0) for j,cap in enumerate(CAPS)]
    eligible=[int(AVAILABLE[cap] and selected==cap) for cap in CAPS]
    abort=[106 if selected==i and left[i]<=0 else 0 for i in range(N)]
    return [*[int(request and start==i) for i in range(N)],
            *[op if request and start==i else -1 for i in range(N)],
            current,selected,actor,update,*fronts,*clocks,*eligible,*abort]


def step(router,state=(-1,0,-1,-1,-1),*,token=0,role=0,outer=1,start=1,op=-1,reserved=0,
         grants=(1,1,1,0),tickets=(41,41,41,-1),left=(100,100,100,100),source=(1,0,1,0,0),boundary=-1):
    graph,_=router
    got=graph.step([*state,token,role,outer,*grants,*tickets,*left,*source,start,op,reserved,boundary])
    expected=reference(state,role,outer,start,op,reserved,grants,tickets,left,source,token,boundary)
    np.testing.assert_array_equal(got,expected)
    return got


def test_native_field_and_actor_owned_fields_cannot_invoke_each_other(router):
    row=step(router,[0,2,41,-1,-1],start=1)
    assert row[:N].tolist()==[0,0,0,0]
    assert row[8:12].tolist()==[0,0,0,1]
    assert row[12:16].tolist()==[1,0,0,0]
    # MODEL provenance inside an actor field is unchanged; outer0 freezes skills
    # while native permission still lets the actor parser consume its own field.
    row=step(router,outer=0,start=1)
    assert row[:N].sum()==0 and row[10]==1
    assert row[12:21].sum()==0
    row=step(router,[0,1,41,-1,-1],outer=0,start=1)
    assert row[8:12].tolist()==[0,-1,0,0]


def test_forced_results_have_readers_but_cannot_make_new_calls(router):
    row=step(router,[0,3,41,0,0],role=1,start=1)
    assert row[:N].sum()==0
    assert row[12:16].tolist()==[1,0,0,0]
    assert row[16:21].tolist()==[1,0,1,0,0]  # Echo observes; its frontend stays idle
    assert row[21:26].tolist()==[1,0,0,0,0]  # Observer output cannot become a new call
    row=step(router,[0,3,41,0,0],role=0,start=1)
    assert row[9]==-1 and row[11]==0 and row[16:21].sum()==0


def test_denied_unavailable_stale_and_history_exhausted_routes_are_closed(router):
    row=step(router,grants=(0,0,0,0))
    assert row[:4].tolist()==[0,1,0,0] and row[9]==-1
    assert row[16:26].sum()==0
    row=step(router,start=3,grants=(1,1,1,1),tickets=(41,41,41,41))
    assert row[3]==1 and row[9]==-1 and row[16:26].sum()==0
    row=step(router,[0,1,41,-1,-1],role=5,tickets=(42,41,41,-1),start=-1)
    assert row[9]==-1 and row[11]==0 and row[16:21].sum()==0
    row=step(router,[1,1,41,-1,-1],left=(100,0,100,100))
    assert row[13]==1 and row[17]==0 and row[27]==106


def test_random_source_and_permission_differential(router):
    rng=np.random.default_rng(8)
    for _ in range(500):
        owner=int(rng.choice([-1,0,1,2]))
        state=[owner,0 if owner<0 else int(rng.integers(1,5)),-1 if owner<0 else 41,-1,-1]
        if owner>=0 and rng.integers(2):state[3:]=[owner,0]
        step(router,state,role=int(rng.integers(8)),outer=int(rng.integers(2)),start=int(rng.integers(-1,N)),
             op=int(rng.integers(-1,4)),reserved=int(rng.integers(2)),
             grants=tuple(map(int,rng.integers(2,size=N))),tickets=tuple(map(int,rng.choice([-1,41,42],size=N))),
             left=tuple(map(int,rng.choice([0,1,20],size=N))),source=tuple(map(int,rng.integers(2,size=C))),
             boundary=int(rng.integers(-1,N)))


def test_only_bos_seeds_idle_histories_and_unowned_prose_is_quiescent(router):
    row=step(router,token=42,start=-1)
    assert row[8:12].tolist()==[-1,-1,1,1]
    assert row[12:26].sum()==0


def test_declared_return_boundary_observers_do_not_receive_literals_or_ownership(router):
    row=step(router,[1,1,41,-1,-1],start=-1,boundary=1,token=42)
    assert row[16:21].tolist()==[0,1,1,0,1]
    assert row[12:16].tolist()==[0,1,0,0]  # observer frontend remains disabled
    assert row[21:26].tolist()==[0,1,0,0,1]  # observer output cannot win composition
    row=step(router,[0,2,41,-1,-1],start=-1,boundary=0,token=42)
    assert row[16:21].tolist()==[1,0,0,0,0]  # literal field never opens observer span
    row=step(router,[1,1,41,-1,-1],start=-1,boundary=1,outer=0)
    assert row[16:21].sum()==0
    row=step(router,[1,1,41,-1,-1],start=-1,boundary=1,role=5,tickets=(41,42,41,-1))
    assert row[16:21].sum()==0
    row=step(router,token=0,start=-1)
    assert row[12:16].tolist()==[1,1,1,0]
    assert row[16:21].tolist()==[1,1,1,0,1]
