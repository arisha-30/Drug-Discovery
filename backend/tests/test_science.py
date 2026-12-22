"""All synthetic molecules and random weights in this file are TEST FIXTURES only."""
import ast
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from rdkit import Chem
from app import original as n
from app.science import Engine, analytics, discretize, draw, molecule_record

def reference_namespace():
    text=(Path(__file__).parents[2]/'docs/notebook-code.txt').read_text(encoding='utf-8')
    selected=[]
    for cell in text.split('\n\n# ---- CELL ----\n\n'):
        if cell.startswith(('NUM_ATOMS','def smiles_to_graph','class GraphGenerator','class RelationalGraphConvLayer','class GraphDiscriminator')):
            selected.append(cell)
    scope={'np':np,'torch':torch,'nn':torch.nn,'F':torch.nn.functional,'Chem':Chem}
    exec('\n\n'.join(selected),scope)
    return scope

def test_architecture_and_conversion_match_original_fixed_latents():
    ref=reference_namespace()
    torch.manual_seed(27)
    original=ref['GraphGenerator'](169,5,9,5).eval()
    refactored=n.GraphGenerator(169,5,9,5).eval()
    refactored.load_state_dict(original.state_dict())
    z=torch.tensor(np.random.RandomState(55).normal(0,1,(4,169)),dtype=torch.float32)
    with torch.no_grad():
        expected=original(z); actual=refactored(z)
    for a,b in zip(expected,actual): torch.testing.assert_close(a,b,rtol=0,atol=0)
    d1=ref['GraphDiscriminator'](169,5,5).cpu().eval(); d2=n.GraphDiscriminator(169,5,5).cpu().eval()
    d2.load_state_dict(d1.state_dict())
    torch.testing.assert_close(d1(*expected),d2(*actual),rtol=0,atol=0)
    for smiles in ['CC','CC.OO','C=C','C#N','c1ccccc1','C']:
        adj,feat=n.smiles_to_graph(smiles)
        assert Chem.MolToSmiles(n.graph_to_molecule(adj,feat))==Chem.MolToSmiles(ref['graph_to_molecule'](adj,feat))

def test_discretization_exactly_matches_notebook():
    rng=np.random.RandomState(5)
    a=torch.tensor(rng.random((1,5,9,9))); f=torch.tensor(rng.random((1,9,5)))
    actual=discretize(a,f)
    expected_a=torch.nn.functional.relu(torch.nn.functional.one_hot(torch.argmax(a,dim=1),5).permute(0,3,1,2)-torch.eye(9).view(1,1,9,9)).numpy()[0]
    expected_f=torch.nn.functional.one_hot(torch.argmax(f,dim=2),5).numpy()[0]
    np.testing.assert_array_equal(actual[0],expected_a);np.testing.assert_array_equal(actual[1],expected_f)

def test_padding_isolated_nodes_components_and_drawings(tmp_path,monkeypatch):
    import app.science as science
    monkeypatch.setattr(science,'ARTIFACTS',tmp_path)
    engine=Engine()
    adj,feat=n.smiles_to_graph('CC.OO')
    mol=n.graph_to_molecule(adj,feat)
    row=molecule_record(mol,{'final_to_raw':[0,1,2,3]},0,engine,False)
    assert row['components']==2 and row['connected'] is False
    assert row['smiles']=='CC.OO'
    assert len(row['graph']['nodes'])==4 and len(row['graph']['edges'])==2
    assert row['metrics']['sa'] is None and row['novel'] is None
    assert '<svg' in draw(row['molblock'])
    assert draw(row['molblock'],'png').startswith(b'\x89PNG')
    single=n.graph_to_molecule(*n.smiles_to_graph('C'))
    assert Chem.MolToSmiles(single)==''  # Original removes isolated atoms, including methane.
    # A removed interior slot must not renumber raw provenance.
    mapping=[0,3,5,8]; padded_a=np.zeros((5,9,9));padded_a[4]=1;padded_f=np.zeros((9,5));padded_f[:,4]=1
    for final,raw in enumerate(mapping): padded_f[raw]=feat[final]
    for i,ri in enumerate(mapping):
        for j,rj in enumerate(mapping): padded_a[:,ri,rj]=adj[:,i,j]
    keep=np.where((np.argmax(padded_f,axis=1)!=4)&(np.sum(padded_a[:-1],axis=(0,1))!=0))[0]
    assert keep.tolist()==mapping
    assert Chem.MolToSmiles(n.graph_to_molecule(padded_a,padded_f))=='CC.OO'

def test_statistics_denominators_and_missing_values():
    rows=[{'smiles':'CC','connected':True,'novel':True,'metrics':{'qed':.3,'logp':1.,'sa':None,'np':None,'drug_candidate':None,'molecular_weight':30.},'atom_count':2,'id':i,'graph':{'edges':[{'data':{'bond_type':'SINGLE'}}]}} for i in range(2)]
    result=analytics({'results':rows,'attempted':4,'accepted':2})
    assert result['counts']['duplicates']==1 and result['counts']['invalid']==2
    assert result['rates']['notebook_validity']==.5 and result['rates']['uniqueness']==.5
    assert sum(p['count'] for p in result['properties']['qed']['histogram'])==2
    assert result['properties']['sa']=={'histogram':[],'available':0,'missing':2}
    empty=analytics({'results':[],'attempted':0,'accepted':0})
    assert empty['rates']['notebook_validity'] is None

def test_supplied_checkpoint_fixed_latent_equivalence():
    import app.science as science
    path=science.ARTIFACTS/'GraphGAN_best.ckpt'
    if not path.exists(): pytest.skip('Original checkpoint not supplied; trained inference equivalence unverified')
    engine=Engine(); assert engine.generator is not None
    ref=reference_namespace()['GraphGenerator'](169,5,9,5).to(engine.device).eval()
    state=torch.load(path,map_location='cpu',weights_only=True); state=state.get('state_dict',state)
    keys={k.removeprefix('_generator.'):v for k,v in state.items() if k.startswith('_generator.')}
    ref.load_state_dict(keys or state,strict=True)
    z=torch.tensor(np.random.RandomState(991).normal(0,1,(1,169)),dtype=torch.float32,device=engine.device)
    with torch.inference_mode():
        a=ref(z); b=engine.generator(z)
    for x,y in zip(a,b): torch.testing.assert_close(x,y,rtol=0,atol=0)
    for x,y in zip(discretize(*a),discretize(*b)): np.testing.assert_array_equal(x,y)
