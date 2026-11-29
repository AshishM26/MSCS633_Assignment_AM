from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fairness_lab.data import load_data, split_data, age_group
from fairness_lab.pipeline import weights_for_training, FEATURES
from fairness_lab.metrics import evaluate, training_spd
from fairness_lab.run import run

DATA=Path(__file__).resolve().parents[1]/'data/raw/german.data'

@pytest.fixture(scope='module')
def data(): return load_data(DATA)

def test_schema_boundary_and_labels(data):
    assert len(data)==1000
    assert ((data.age>=25).astype(int)==data.age_group).all()
    assert [age_group(x) for x in (24,25,26)]==[0,1,1]
    assert (data.label==data.credit.map({1:1,2:0})).all()
    assert 'age' not in FEATURES and 'personal_status' not in FEATURES

def test_split_and_training_weights(data):
    train,test=split_data(data,42,.3)
    assert set(train.index).isdisjoint(test.index)
    original,weighted=weights_for_training(train)
    assert len(weighted.instance_weights)==len(train)
    assert np.all(weighted.instance_weights>0) and np.isfinite(weighted.instance_weights).all()
    assert np.ptp(weighted.instance_weights)>0
    assert np.all(original.instance_weights==1)
    assert abs(training_spd(weighted))<1e-12

def test_metric_signs():
    # Under-25 selection rate 1/2, older selection rate 1; TPR .5 vs 1; FPR .5 vs 1.
    df=pd.DataFrame({'age_group':[0,0,0,0,1,1,1,1], 'label':[1,1,0,0,1,1,0,0]})
    pred=np.array([1,0,1,0,1,1,1,1])
    metrics,groups=evaluate(df,pred,np.array([.9,.1,.8,.2,.9,.8,.7,.6]))
    assert metrics['SPD']==pytest.approx(-.5)
    assert metrics['DI']==pytest.approx(.5)
    assert metrics['EOD']==pytest.approx(-.5)
    assert metrics['AOD']==pytest.approx(-.5)
    assert groups[0]['TPR']==pytest.approx(.5)

def test_determinism_and_test_identity(tmp_path):
    first=run(output_dir=tmp_path/'one')
    second=run(output_dir=tmp_path/'two')
    assert first['models']==second['models']
    assert first['test_ids']['baseline']==first['test_ids']['mitigated']==second['test_ids']['baseline']
    assert not set(first['train_ids']) & set(first['test_ids']['baseline'])

def test_runner_reweighs_only_training_rows(tmp_path, monkeypatch, data):
    import fairness_lab.run as runner
    real = runner.weights_for_training
    observed = []
    def spy(frame):
        observed.append(set(frame.index))
        return real(frame)
    monkeypatch.setattr(runner, 'weights_for_training', spy)
    result = runner.run(output_dir=tmp_path)
    assert observed == [set(result['train_ids'])]
    assert observed[0].isdisjoint(result['test_ids']['baseline'])
