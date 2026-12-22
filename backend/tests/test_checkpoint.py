"""Temporary random TEST weights verify loader mechanics, not trained-model accuracy."""
import pytest
import torch
import app.science as science
from app import original as n

def test_strict_checkpoint_loading_and_rejection(tmp_path,monkeypatch):
    monkeypatch.setattr(science,'ARTIFACTS',tmp_path)
    monkeypatch.setenv('DEVICE','cpu')
    torch.manual_seed(4)
    generator=n.GraphGenerator(169,5,9,5)
    state={'_generator.'+k:v for k,v in generator.state_dict().items()}
    torch.save({'state_dict':state},tmp_path/'GraphGAN_best.ckpt')
    engine=science.Engine()
    assert engine.status()['ready'] and not engine.generator.training
    assert len(engine.checkpoint)==64
    z=torch.ones(1,169)
    with torch.inference_mode():
        for a,b in zip(generator(z),engine.generator(z)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    state['_generator.z_proj.0.weight']=torch.zeros(1,1)
    torch.save({'state_dict':state},tmp_path/'GraphGAN_best.ckpt')
    rejected=science.Engine()
    assert not rejected.status()['ready'] and not rejected.resources['checkpoint']['loaded']

def test_metrics_undefined_are_null():
    assert science.safe_number(lambda:float('nan')) is None
    assert science.safe_number(lambda:float('inf')) is None
    assert science.safe_number(lambda:None) is None
