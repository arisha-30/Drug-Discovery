"""Service integration tests use explicitly synthetic test-only samples, never application demos."""
import csv
import io
import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app import main, original as n
import app.science as science

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'DATA',tmp_path/'jobs')
    monkeypatch.setattr(science,'ARTIFACTS',tmp_path/'missing')
    monkeypatch.setenv('TRAINING_HISTORY',str(tmp_path/'missing.csv'))
    main.jobs.clear()
    with TestClient(main.app) as c: yield c
    main.jobs.clear()

def wait_job(client,identifier):
    for _ in range(100):
        j=client.get('/jobs/'+identifier).json()
        if j['state'] not in ['running','queued']:return j
        time.sleep(.02)
    raise AssertionError('Job did not finish')

def fixture_engine(monkeypatch,slow=False,valid=True):
    main.engine.generator=object()
    def sample(rng):
        if slow: time.sleep(.06)
        adj,feat=n.smiles_to_graph('CC.OO')
        mol=n.graph_to_molecule(adj,feat) if valid else None
        return mol,{'final_to_raw':[0,1,2,3], 'features':feat.tolist(),'adjacency':adj.tolist(),'discrete_features':feat.tolist(),'discrete_adjacency':adj.tolist(),'latent':[0]*169,'atom_labels':['C','N','O','F','padding'],'bond_labels':['SINGLE','DOUBLE','TRIPLE','AROMATIC','no-bond']}
    monkeypatch.setattr(main.engine,'sample',sample)

def test_missing_resources_and_validation(client):
    assert client.get('/health').status_code==200
    assert client.get('/readiness').status_code==503
    assert client.get('/model-status').json()['ready'] is False
    assert client.post('/generate',json={}).status_code==503
    for request in [{'count':0},{'count':101},{'count':1.5},{'seed':-1},{'max_attempts':2001},{'unknown':2}]:
        assert client.post('/generate',json=request).status_code==422
    assert not client.get('/training-history').json()['available']
    assert client.get('/jobs/unknown').status_code==404

def test_job_graphs_analytics_exports_and_persistence(client,monkeypatch):
    fixture_engine(monkeypatch)
    response=client.post('/generate',json={'count':2,'seed':42,'max_attempts':3})
    assert response.status_code==202
    identifier=response.json()['id']; job=wait_job(client,identifier)
    assert job['state']=='completed' and job['attempted']==2 and job['accepted']==2
    assert job['results'][1]['duplicate'] and not job['results'][0]['connected']
    assert (main.DATA/(identifier+'.json')).is_file()
    stats=client.get(f'/jobs/{identifier}/analytics').json()
    assert stats['rates']['notebook_validity']==1 and stats['rates']['connected_validity']==0
    assert stats['counts']['unique']==1
    assert client.get(f'/jobs/{identifier}/molecules/0/structure').headers['content-type'].startswith('image/svg+xml')
    assert client.get(f'/jobs/{identifier}/molecules/0/structure?format=png').content.startswith(b'\x89PNG')
    payload=client.get(f'/jobs/{identifier}/export?format=json&unique=true').json()
    assert len(payload['results'])==1 and payload['metadata']['seed']==42
    assert 'definitions' in payload['metadata']
    assert len(list(csv.DictReader(io.StringIO(client.get(f'/jobs/{identifier}/export?format=csv').text))))==2
    assert client.get(f'/jobs/{identifier}/export?format=sdf').text.count('$$$$')==2
    assert client.get(f'/jobs/{identifier}/export?format=json&connected=true').json()['results']==[]
    assert client.get(f'/jobs/{identifier}/export?qed_min=.9&qed_max=.2').status_code==422
    assert 'histogram' in client.get(f'/jobs/{identifier}/analytics.csv').text
    assert client.delete('/jobs/'+identifier).status_code==204

def test_limits_cancel_concurrency_and_gallery_dependency(client,monkeypatch):
    fixture_engine(monkeypatch,slow=True,valid=False)
    assert client.post('/generate',json={'selection':'notebook_gallery'}).status_code==422
    assert client.post('/generate',json={'count':10,'max_attempts':1}).status_code==422
    identifier=client.post('/generate',json={'count':1,'max_attempts':2}).json()['id']
    assert client.post('/generate',json={}).status_code==409
    job=wait_job(client,identifier)
    assert job['state']=='partial' and job['attempted']==2
    identifier=client.post('/generate',json={'count':100,'max_attempts':2000}).json()['id']
    assert client.post(f'/jobs/{identifier}/cancel').status_code==200
    assert wait_job(client,identifier)['state']=='cancelled'
    identifier=client.post('/generate',json={'count':1,'max_attempts':2000,'timeout_seconds':1}).json()['id']
    job=wait_job(client,identifier)
    assert job['state']=='partial' and job['attempted']<2000

def test_sparse_real_log_reader(client,tmp_path,monkeypatch):
    p=tmp_path/'metrics.csv';p.write_text('step,epoch,train_generator_loss,train_discriminator_loss,val_valid\n1,0,2,,\n2,0,,3,\n3,1,NaN,,0.5\n',encoding='utf-8')
    monkeypatch.setenv('TRAINING_HISTORY',str(p))
    history=client.get('/training-history').json()
    assert history['available'] and history['checkpoint_marker'] is None
    loss=next(s for s in history['series'] if s['metric']=='train_generator_loss')
    assert loss['points']==[{'x':1.,'value':2.}]
    assert 'metrics.csv' in client.get('/training-history.csv').text

def test_original_gallery_empty_acceptance_is_explicit(client,monkeypatch):
    fixture_engine(monkeypatch)
    main.engine.reference={'CC'}
    def empty_sample(rng):
        adj,feat=n.smiles_to_graph('C')
        return n.graph_to_molecule(adj,feat),{'final_to_raw':[]}
    monkeypatch.setattr(main.engine,'sample',empty_sample)
    identifier=client.post('/generate',json={'count':1,'max_attempts':1,'selection':'notebook_gallery'}).json()['id']
    job=wait_job(client,identifier)
    assert job['accepted']==1 and job['results']==[]
    assert len(job['empty_acceptances'])==1 and 'empty molecule' in job['message']
    assert client.get(f'/jobs/{identifier}/analytics').json()['counts']['valid']==0

def test_tensorboard_event_reader_preserves_step_axis(client,tmp_path,monkeypatch):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    writer=EventFileWriter(str(tmp_path/'events'))
    writer.add_event(Event(wall_time=1.0,step=7,summary=Summary(value=[Summary.Value(tag='train_generator_loss',simple_value=1.25)])))
    writer.flush();writer.close()
    path=next((tmp_path/'events').glob('events.out.tfevents*'))
    monkeypatch.setenv('TRAINING_HISTORY',str(path))
    history=client.get('/training-history').json()
    assert history['available']
    assert history['series'][0]['axis']=='step'
    assert history['series'][0]['points']==[{'x':7,'value':1.25}]
