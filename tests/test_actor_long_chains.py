from tfs import actor_mid_data as D
from tfs.actor_mid_eval import flat_teacher
from tfs.actor_long_chains import prompt,canonical,cases,requests,outcome


def manifest():
    train,test=D.cases()
    return dict(train_cases=train,test_tasks=test)


def test_two_call_syntax_and_canonical_trace_are_unchanged():
    for case in manifest()['test_tasks']['chain']:
        long=[case[1],[case[2],case[4]],case[3]]
        assert prompt(long)==D.prompt(case)
        for mode in ('inline','token'):assert canonical(long,mode)==flat_teacher(case,mode)


def test_longer_cases_keep_arithmetic_in_training_support():
    m=manifest();groups=cases(m)
    allowed={(c[1],c[2]) for c in m['train_cases'] if c[0]=='leaf'}
    assert groups==cases(m)
    for n in (4,8,16):
        assert len(groups[n])==64
        for a,terms,book in groups[n]:
            assert len(terms)==n and a+sum(terms)<=15
            for term in terms:
                assert (a,term) in allowed;a+=term
            for mode in ('inline','token'):assert len(canonical([a-sum(terms),terms,book],mode))<512


def test_correct_final_answer_with_too_few_calls_does_not_pass():
    from types import SimpleNamespace
    case=[1,[1,0,0,0],0]
    # A two-call answer happens to equal the requested four-call answer.
    fake=SimpleNamespace(tokens=[],owners=[],state=dict(serial=2,halt=1),events=[],
        public_answer=lambda:[D.encoded(2,0)],forbidden_nonzero=0)
    r=outcome(fake,case,'inline')
    assert r['answer_correct'] and not r['complete_chain'] and not r['exact_execution']


def test_intermediate_requests_use_previous_results_and_raw_book():
    case=[2,[1,0,2,1],1]
    assert requests(case)==[D.leaf(2,1,2),D.leaf(3,0,2),D.leaf(3,2,2),D.leaf(5,1,1)]
    assert all(isinstance(t,int) for t in canonical(case,'inline'))
