from unittest.mock import patch
import pytest
from python.core.common import native_config
from python.core.native import run_synchronous_study
from python.study3.hybrid512 import candidate, protocol, fill_cache
from python.study3.run import jobs, design
from python.study3.study3_execution import run_job


@pytest.mark.parametrize('suite,total', [('native',4620),('bbob',1320),('cec',825),('inverse',880)])
def test_protocol_and_unchanged_baselines(suite,total):
    with patch('python.study3.run.version', return_value='fixture'):
        old = design('paper',suite,dict(method=dict(population=64,workers=32)))
        new = protocol('paper',suite,dict(method=candidate()))
    assert len(list(jobs(new))) == total
    assert list(jobs(new)) == list(jobs(old))
    for name in old['methods']:
        if name != 'cpso_selected':
            assert old['methods'][name] == new['methods'][name]
    m = new['methods']['cpso_selected']
    assert m['population'] == 512 and m['workers'] * new['processes'] == 32
    assert (new['budget'] - 512) % m['batch'] == 0


def hybrid(cfg,workers,**kwargs):
    return run_synchronous_study(cfg,'sphere',workers=workers,graph_seed=42,coordinate=True,
             local_search=True,quadratic_local=True,partial_restart=True,
             adaptive_refinement=True,update_batch_size=32,**kwargs)


def test_refinement_budget_and_parallel_replay():
    cfg = native_config('sphere',9,42,128,0.38125,'random_k8',512)
    a,info=hybrid(cfg,1)
    b,more=hybrid(cfg,32,backend='fused')
    assert a.best_history == b.best_history
    assert a.function_evaluations == b.function_evaluations == 512+128*32
    assert info['quadratic_trials'] == more['quadratic_trials'] > 0
    assert info['local_trials'] == more['local_trials'] > 0


def test_stall_and_bounds():
    cfg = native_config('sphere',5,42,480,0.38125,'global',512)
    calls=[]
    def objective(x):
        calls.append(tuple(x))
        return 1.
    result, info = hybrid(cfg,1,objective=objective)
    assert len(calls) == result.function_evaluations == 512+480*32
    assert info['triggers'] > 0
    assert info['restart_trials'] > 0
    assert all(cfg.lower_bounds[0] <= v <= cfg.upper_bounds[0] for x in calls for v in x)


def test_process_cache(tmp_path):
    p=protocol('smoke','native',dict(method=candidate()))
    p.update(cases=p['cases'][:2],processes=2,methods={'cpso_selected':p['methods']['cpso_selected']})
    fill_cache(tmp_path,p)
    assert len(list((tmp_path/'runs').glob('*.json'))) == 2


def test_native_inverse_32(tmp_path):
    p=protocol('smoke','inverse',dict(method=candidate()))
    key=next(jobs(p))
    r=run_job(tmp_path,p,key)
    assert r['fe']==p['budget'] and r['local_trials']>0


def test_time_deadline(tmp_path):
    p=protocol('smoke','inverse',dict(method=candidate()))
    key=next(k for k in jobs(p) if k['axis']=='time')
    result=run_job(tmp_path,p | dict(stage='time'),key)
    assert result['elapsed']>=key['budget']
    assert all(t<key['budget'] for _,t,_ in result['trace'])


def test_select_only_uses_development_data(tmp_path,monkeypatch):
    from python.study3 import hybrid512 as module
    monkeypatch.chdir(tmp_path)
    seen=set()
    def fake(folder,spec,key):
        seen.add((key['seed'],key['budget']))
        assert spec['methods']['cpso_selected']['population']==512
        return dict(value=abs(key['candidate']-3))
    monkeypatch.setattr(module,'run_job',fake)
    monkeypatch.setattr(module,'cached_run',lambda folder,key,fn:fn())
    module.select()
    folder=tmp_path/'results/pso512/development'
    selected=module.read(folder/'selected.json')
    assert selected['method']==candidate('global',64)
    assert len(seen)==25 and all(seed<930000 for seed,_ in seen)
    assert module.fingerprint(selected)==module.read(folder/'seal.json')['sha256']
