"""The pre-existing screen excludes same-interval claims even with later fitted change points."""
import importlib
import numpy as np
from test_layerorder import _design, _run
from kudirect.extra import persistence_contrast
import pandas as pd

def test_pre_existing_with_later_point_estimate_is_excluded(monkeypatch):
    module=importlib.import_module('kudirect.layerorder')
    original=module._fit_layer
    def fit(*args,**kw):
        f=original(*args,**kw)
        f['pre_q'][:3]=.001
        return f
    monkeypatch.setattr(module,'_fit_layer',fit)
    r=_run(*_design(start_a=2,start_b=2),n_boot=300)
    assert (r.loc[['p0','p1','p2'],['change_point_a','change_point_b']].to_numpy()==2).all()
    assert r.same_sampling_interval_q.isna().all()
    assert not r.layer_order_call.eq('same sampling interval').any()

def test_exhaustive_module_p_is_not_plus_one_corrected(monkeypatch):
    shape=importlib.import_module('kudirect.shape')
    res=pd.DataFrame({'divergence_call':['divergence']*4,'difference_persistence_ratio':[0.,0.,1.,1.]},
                     index=list('abcd'))
    mods=dict(zip('abcd','ABCD')); sides=dict(zip('ABCD',['left','left','right','right']))
    monkeypatch.setattr(shape,'_relabellings',lambda *a:(np.array([[1,1,0,0],[1,0,1,0],[1,0,0,1]],bool),True))
    r=persistence_contrast(res,mods,sides,('left','right'),key='index',min_members=1,min_divergence=1)
    assert r['exact'] and r['p']==1/3
