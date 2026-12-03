from types import SimpleNamespace

import numpy as np

from causaltwin import pipeline


def test_matched_map_replays_only_source_probes_and_same_noise_indices(monkeypatch):
    worlds=[SimpleNamespace(weight=.3,name='a'),SimpleNamespace(weight=.7,name='b')]
    prep=SimpleNamespace(worlds=worlds,A=np.zeros((4,9)),sc=SimpleNamespace(hist=np.zeros((1,4,10))))
    source={'policy':'dop','applied_probes':[['u_air',1.5,2],['u_pump',3.,4]]}
    calls=[]
    def probe(sc,hist,pr,seed,k):
        calls.append((tuple(pr),seed,k))
        return np.zeros((pr[2],9)),hist,False
    monkeypatch.setattr(pipeline,'run_probe_on_plant',probe)
    monkeypatch.setattr(pipeline,'apply_posterior',lambda ws,W,A,rows,lever:np.array([.8,.2]))
    selected=[]
    def matrix(ws,*args,**kwargs):
        selected.extend(ws)
        return np.zeros((1,len(pipeline.CANDS)+1))
    monkeypatch.setattr(pipeline,'pfail_matrix',matrix)
    monkeypatch.setattr(pipeline,'_result',lambda prep,name,seed,fix,kind,hist,elapsed,used,failed,pcost,extra:
                        {'elapsed':elapsed,'used':used,'pcost':pcost,**extra})
    result=pipeline.matched_probe_map(prep,12,source)
    assert calls==[(('u_air',1.5,2),12,0),(('u_pump',3.,4),12,1)]
    assert selected==[worlds[0]]
    assert result['elapsed']==6
    assert result['matched_source_policy']=='dop'
    assert result['pcost']==sum(pipeline._probe_cost(p) for p in source['applied_probes'])


def test_failed_source_probe_is_not_hidden_by_final_map_fix(monkeypatch):
    worlds=[SimpleNamespace(weight=1.,name='a')]
    prep=SimpleNamespace(worlds=worlds,A=np.zeros((4,9)),sc=SimpleNamespace(hist=np.zeros((1,4,10))))
    monkeypatch.setattr(pipeline,'run_probe_on_plant',lambda sc,hist,*args:(np.zeros((2,9)),hist,True))
    monkeypatch.setattr(pipeline,'apply_posterior',lambda *args:np.array([1.]))
    monkeypatch.setattr(pipeline,'pfail_matrix',lambda *args,**kwargs:np.zeros((1,len(pipeline.CANDS)+1)))
    monkeypatch.setattr(pipeline,'_result',lambda prep,name,seed,fix,kind,hist,elapsed,used,failed,pcost,extra:{'failed_probe':failed})
    r=pipeline.matched_probe_map(prep,12,{'policy':'dop','applied_probes':[['u_air',1.5,2]]})
    assert r['failed_probe']
