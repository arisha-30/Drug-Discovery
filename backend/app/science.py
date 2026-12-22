"""Deployment adapter around verbatim notebook science in original.py."""
import gzip
import hashlib
import io
import json
import math
import os
import pickle
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from . import original as n

ARTIFACTS = Path(os.getenv('ARTIFACT_DIR', 'artifacts'))
DEFINITIONS = {
    'notebook_validity': 'Nonempty sanitized molecules / all attempted samples (valid_lambda).',
    'connected_validity': 'Nonempty molecules without * or . in canonical SMILES / all attempts (valid_lambda_special).',
    'uniqueness': 'Distinct canonical SMILES / notebook-valid attempts.',
    'novelty': 'Notebook-valid attempts whose canonical SMILES is absent from the exact supplied SMILES strings / notebook-valid attempts. Reference-relative; dataset is not recanonicalized.',
    'qed': 'RDKit QED drug-likeness, dimensionless [0,1]; not efficacy or safety.',
    'logp': 'RDKit Crippen calculated octanol/water logP, dimensionless; not measured solubility.',
    'sa': 'Original notebook synthetic accessibility score, 1 (easier) to 10 (harder). Requires SA_score.pkl.gz.',
    'np': 'Original unnormalized natural-product score. Requires NP_score.pkl.gz.',
    'drug_candidate': 'Original notebook heuristic combining normalized logP bump, normalized SA and novelty, divided by 4. Not a probability of therapeutic success.',
    'molecular_weight': 'RDKit average molecular weight in g/mol.',
    'duplicates': 'Notebook-valid attempts minus distinct canonical SMILES; overlaps with connected/novel categories.',
}

def safe_number(fn):
    try:
        value = float(fn())
        return value if math.isfinite(value) else None
    except (ValueError, TypeError, AttributeError, RuntimeError, ZeroDivisionError, OverflowError):
        return None

class Engine:
    def __init__(self):
        self.generator = None
        self.checkpoint = None
        self.device = os.getenv('DEVICE', 'auto')
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.resources = {}
        self.error = None
        self.reference = None
        for name, filename in [('reference', 'smiles.txt'), ('sa', 'SA_score.pkl.gz'), ('np', 'NP_score.pkl.gz')]:
            path = ARTIFACTS / filename
            self.resources[name] = {'loaded': False, 'file': filename, 'message': f'Supply artifacts/{filename} and restart backend.'}
            if path.exists():
                try:
                    if name == 'reference':
                        # Keep exact strings, as notebook membership tests do. Remove line endings only.
                        values = path.read_text(encoding='utf-8').splitlines()
                        if not values: raise ValueError('Empty reference file')
                        n.SMILES = values
                        self.reference = set(values)
                    else:
                        # Operator-mounted, trusted original scoring artifacts only; never accept uploads.
                        with gzip.open(path, 'rb') as f: values = pickle.load(f)
                        if name == 'sa': n.SA_model = {i[j]: float(i[0]) for i in values for j in range(1, len(i))}
                        else: n.NP_model = values
                    self.resources[name].update(loaded=True, message='Loaded', sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                except Exception:
                    self.resources[name]['message'] = 'Could not load resource; verify original file format.'
        path = ARTIFACTS / 'GraphGAN_best.ckpt'
        self.resources['checkpoint'] = {'loaded': False, 'file': path.name, 'message': 'Supply artifacts/GraphGAN_best.ckpt and restart backend.'}
        if path.exists():
            try:
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                state = checkpoint.get('state_dict', checkpoint)
                generator = n.GraphGenerator(n.LATENT_DIM, n.BOND_DIM, n.NUM_ATOMS, n.ATOM_DIM)
                gen_state = {k.removeprefix('_generator.'): v for k, v in state.items() if k.startswith('_generator.')}
                generator.load_state_dict(gen_state or state, strict=True)
                self.generator = generator.to(self.device).eval()
                self.checkpoint = hashlib.sha256(path.read_bytes()).hexdigest()
                self.resources['checkpoint'].update(loaded=True, message='Generator loaded with strict key and shape checks.', sha256=self.checkpoint)
                disc_state = {k.removeprefix('_discriminator.'): v for k, v in state.items() if k.startswith('_discriminator.')}
                if disc_state:
                    discriminator = n.GraphDiscriminator(n.LATENT_DIM, n.BOND_DIM, n.ATOM_DIM)
                    discriminator.load_state_dict(disc_state, strict=True)
                    self.discriminator = discriminator.to(self.device).eval()
            except Exception:
                self.generator = None
                self.checkpoint = None
                self.error = 'Checkpoint load failed. Expected original Lightning state_dict or generator state_dict. See backend logs.'
                self.resources['checkpoint'].update(loaded=False, message=self.error)
                import logging
                logging.exception('Checkpoint load failed')

    def status(self):
        return {'ready': self.generator is not None, 'device': self.device, 'resources': self.resources,
                'latent_dim': n.LATENT_DIM, 'max_atoms': n.NUM_ATOMS, 'atom_types': ['C','N','O','F','padding'],
                'bond_types': ['SINGLE','DOUBLE','TRIPLE','AROMATIC','no-bond'], 'checkpoint_sha256': self.checkpoint}

    def sample(self, rng):
        z = torch.tensor(rng.normal(0, 1, (1, n.LATENT_DIM)), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            a, f = self.generator(z)
            adj, feat = discretize(a, f)
        mol = n.graph_to_molecule(adj, feat)
        keep = np.where((np.argmax(feat, axis=1) != n.ATOM_DIM - 1) & (np.sum(adj[:-1], axis=(0, 1)) != 0))[0]
        raw = {'adjacency': a[0].cpu().tolist(), 'features': f[0].cpu().tolist(),
               'discrete_adjacency': adj.tolist(), 'discrete_features': feat.tolist(), 'final_to_raw': keep.tolist(),
               'latent': z[0].cpu().tolist(), 'atom_labels': ['C','N','O','F','padding'],
               'bond_labels': ['SINGLE','DOUBLE','TRIPLE','AROMATIC','no-bond']}
        return mol, raw

def discretize(a, f):
    adj = torch.nn.functional.relu(torch.nn.functional.one_hot(torch.argmax(a, dim=1), n.BOND_DIM).permute(0,3,1,2)
           - torch.eye(n.NUM_ATOMS, device=a.device).view(1,1,n.NUM_ATOMS,n.NUM_ATOMS)).cpu().numpy()[0]
    feat = torch.nn.functional.one_hot(torch.argmax(f, dim=2), n.ATOM_DIM).cpu().numpy()[0]
    return adj, feat

def molecule_record(mol, raw, index, engine, duplicate):
    smiles = Chem.MolToSmiles(mol)
    fragments = Chem.GetMolFrags(mol)
    components = {atom: i for i, frag in enumerate(fragments) for atom in frag}
    kept = raw['final_to_raw']
    metrics = {
        # Same underlying notebook calculations, but unavailable values remain null in the API.
        # The notebook's aggregate helpers substitute 0/-3 for failures; those legacy formulas
        # remain verbatim in original.py and are not misrepresented as measured properties.
        'qed': safe_number(lambda: n.QED.qed(mol)),
        'logp': safe_number(lambda: n.Crippen.MolLogP(mol)),
        'molecular_weight': safe_number(lambda: Descriptors.MolWt(mol)),
        'sa': safe_number(lambda: n.MolecularMetrics.synthetic_accessibility_score_scores([mol])[0]) if engine.resources['sa']['loaded'] else None,
        'np': safe_number(lambda: n.MolecularMetrics.natural_product_scores([mol])[0]) if engine.resources['np']['loaded'] else None,
        'drug_candidate': safe_number(lambda: n.MolecularMetrics.drugcandidate_scores([mol])[0]) if engine.resources['sa']['loaded'] and engine.reference is not None else None,
    }
    # Coordinates and graphs are derived from this molecule, never from an image or canonical reordering.
    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    nodes = [{'data': {'id': str(a.GetIdx()), 'index': a.GetIdx(), 'raw_index': kept[a.GetIdx()], 'element': a.GetSymbol(),
                         'component': components[a.GetIdx()], 'charge': a.GetFormalCharge(), 'aromatic': a.GetIsAromatic(),
                         'hydrogens': a.GetTotalNumHs(), 'degree': a.GetDegree()},
              'position': {'x': conf.GetAtomPosition(a.GetIdx()).x * 65, 'y': -conf.GetAtomPosition(a.GetIdx()).y * 65}} for a in mol.GetAtoms()]
    edges = [{'data': {'id': 'b'+str(b.GetIdx()), 'source': str(b.GetBeginAtomIdx()), 'target': str(b.GetEndAtomIdx()),
                        'bond_type': str(b.GetBondType()), 'order': b.GetBondTypeAsDouble(), 'aromatic': b.GetIsAromatic()}} for b in mol.GetBonds()]
    return {'id': index, 'smiles': smiles, 'metrics': metrics, 'connected': bool(n.MolecularMetrics.valid_lambda_special(mol)),
            'components': len(fragments), 'duplicate': duplicate, 'novel': smiles not in engine.reference if engine.reference is not None else None,
            'atom_count': mol.GetNumAtoms(), 'graph': {'nodes': nodes, 'edges': edges}, 'raw': raw,
            'molblock': Chem.MolToMolBlock(mol), 'accepted': False}

def draw(molblock, fmt='svg'):
    mol = Chem.MolFromMolBlock(molblock)
    drawer = rdMolDraw2D.MolDraw2DSVG(650, 420) if fmt == 'svg' else rdMolDraw2D.MolDraw2DCairo(650, 420)
    drawer.drawOptions().addAtomIndices = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()

def analytics(job):
    rows = job['results']; attempts = job['attempted']; valid = len(rows)
    unique = len({r['smiles'] for r in rows}); connected = sum(r['connected'] for r in rows)
    props = {}
    for key in ['qed','logp','sa','np','drug_candidate','molecular_weight']:
        values = [r['metrics'][key] for r in rows if r['metrics'].get(key) is not None]
        hist = []
        if values:
            counts, bins = np.histogram(values, bins=min(10, max(1, len(values))))
            hist = [{'bin': f'{bins[i]:.3g}–{bins[i+1]:.3g}', 'lower': float(bins[i]), 'upper': float(bins[i+1]), 'count': int(c)} for i,c in enumerate(counts)]
        props[key] = {'histogram': hist, 'available': len(values), 'missing': valid-len(values)}
    atom_counts = {}; bonds = {}
    for r in rows:
        atom_counts[str(r['atom_count'])] = atom_counts.get(str(r['atom_count']), 0)+1
        for b in r['graph']['edges']:
            name = b['data']['bond_type']; bonds[name] = bonds.get(name, 0)+1
    return {'population': 'All notebook-valid attempts, including duplicates and unaccepted outputs; display filters do not change these statistics.',
            'counts': {'attempted': attempts, 'valid': valid, 'invalid': attempts-valid, 'unique': unique, 'duplicates': valid-unique, 'connected': connected, 'accepted': job['accepted'], 'empty_accepted':len(job.get('empty_acceptances',[]))},
            'rates': {'notebook_validity': valid/attempts if attempts else None, 'connected_validity': connected/attempts if attempts else None,
                      'uniqueness': unique/valid if valid else None, 'novelty': sum(bool(r['novel']) for r in rows)/valid if valid and all(r['novel'] is not None for r in rows) else None},
            'properties': props, 'atom_counts': [{'bin': k, 'count': v} for k,v in sorted(atom_counts.items(), key=lambda x:int(x[0]))],
            'bond_types': [{'bin': k, 'count': v} for k,v in bonds.items()],
            'scatter': [{'qed': r['metrics']['qed'], 'logp': r['metrics']['logp'], 'id': r['id']} for r in rows if r['metrics']['qed'] is not None and r['metrics']['logp'] is not None],
            'definitions': DEFINITIONS}
