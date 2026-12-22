import copy
import csv
import io
import json
import logging
import os
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem, rdBase
import torch
from .science import Engine, analytics, draw, molecule_record, DEFINITIONS
from .history import read_history
from .schemas import MolecularGraph, RawTensors, ModelStatus, AnalyticsResponse, HistoryResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger('molecular-studio')
MAX_ATTEMPTS = 2000
DATA = Path(os.getenv('DATA_DIR', 'data'))
lock = threading.RLock()
jobs = {}
engine = None
pool = ThreadPoolExecutor(max_workers=1)

class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    count: int = Field(default=12, ge=1, le=100, strict=True)
    seed: int | None = Field(default=None, ge=0, le=4294967295, strict=True)
    max_attempts: int = Field(default=500, ge=1, le=MAX_ATTEMPTS, strict=True)
    timeout_seconds: int = Field(default=120, ge=1, le=300, strict=True)
    selection: Literal['all_valid', 'notebook_gallery'] = 'all_valid'

class CreatedJob(BaseModel):
    id: str

class Molecule(BaseModel):
    id: int
    smiles: str
    metrics: dict[str, float | None]
    connected: bool
    components: int
    duplicate: bool
    novel: bool | None
    atom_count: int
    accepted: bool
    graph: MolecularGraph
    raw: RawTensors
    molblock: str

class Job(BaseModel):
    id: str
    state: Literal['queued','running','completed','partial','cancelled','failed','interrupted']
    settings: GenerateRequest
    seed: int
    attempted: int
    accepted: int
    results: list[Molecule]
    message: str
    created_at: str
    checkpoint_sha256: str | None
    provenance: dict
    elapsed_seconds: float
    progress: list[dict]
    cancel_requested: bool
    empty_acceptances: list[dict] = Field(default_factory=list)

def persist(job):
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / (job['id']+'.json')
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(job, allow_nan=False), encoding='utf-8')
    tmp.replace(target)

@asynccontextmanager
async def lifespan(app):
    global engine
    engine = Engine()
    DATA.mkdir(parents=True, exist_ok=True)
    for path in DATA.glob('*.json'):
        try:
            job = Job.model_validate_json(path.read_text(encoding='utf-8')).model_dump()
            if job['state'] in ['queued','running']:
                job.update(state='interrupted', message='Server restarted; partial results retained.')
                persist(job)
            jobs[job['id']] = job
        except Exception: log.warning('Skipped invalid saved job: %s', path.name)
    yield
    with lock:
        for job in jobs.values():
            if job['state'] in ['queued','running']: job['cancel_requested'] = True

app = FastAPI(title='Small Molecular Graph Generation', version='1.0.0', lifespan=lifespan, root_path=os.getenv('ROOT_PATH', '/api'),
              description='Research inference service. No fabricated outputs. API schemas and metric definitions included.')
origins = [s.strip() for s in os.getenv('CORS_ORIGINS','http://localhost:3000,http://127.0.0.1:3000').split(',') if s.strip()]
if '*' in origins: raise RuntimeError('Explicit CORS origins are required')
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=['GET','POST','DELETE'], allow_headers=['Content-Type'])

@app.get('/health')
def health(): return {'status':'ok'}

@app.get('/readiness')
def readiness():
    if engine is None or not engine.status()['ready']: raise HTTPException(503, 'Checkpoint unavailable; see /model-status.')
    return {'ready': True}

@app.get('/model-status', response_model=ModelStatus)
def status(): return engine.status()

@app.get('/definitions')
def definitions(): return DEFINITIONS

@app.get('/training-history', response_model=HistoryResponse)
def history(): return read_history()

def get_job(identifier):
    if identifier not in jobs: raise HTTPException(404, 'Job not found')
    return jobs[identifier]

@app.get('/jobs')
def list_jobs():
    with lock:
        return [{k:j[k] for k in ['id','state','created_at','attempted','accepted','seed']} for j in sorted(jobs.values(), key=lambda x:x['created_at'], reverse=True)]

@app.get('/jobs/{identifier}', response_model=Job)
def job_status(identifier: str):
    with lock: return copy.deepcopy(get_job(identifier))

@app.post('/generate', response_model=CreatedJob, status_code=202)
def generate(request: GenerateRequest):
    if engine.generator is None: raise HTTPException(503, 'Supply artifacts/GraphGAN_best.ckpt and restart backend. See Model status for details.')
    if request.max_attempts < request.count: raise HTTPException(422, 'Attempt limit must be at least the requested count.')
    if request.selection == 'notebook_gallery' and engine.reference is None:
        raise HTTPException(422, 'Notebook gallery selection requires original artifacts/smiles.txt for its novelty rejection rule.')
    with lock:
        if any(j['state'] in ['running','queued'] for j in jobs.values()): raise HTTPException(409, 'Another generation job is active. Wait or cancel it.')
        if len(jobs) >= 100: raise HTTPException(409, 'Saved-job limit reached. Export and delete an old job first.')
        identifier = str(uuid.uuid4())
        job = {'id':identifier, 'state':'queued', 'settings':request.model_dump(), 'seed':request.seed if request.seed is not None else secrets.randbits(32),
               'attempted':0, 'accepted':0, 'results':[], 'message':'Queued', 'created_at':datetime.now(timezone.utc).isoformat(),
               'checkpoint_sha256':engine.checkpoint, 'provenance':{'torch':torch.__version__, 'rdkit':rdBase.rdkitVersion,
                'numpy':np.__version__, 'device':engine.device, 'resources':engine.resources, 'source':'Notebook generator with unchanged conversion; bounded one-sample inference.'},
               'elapsed_seconds':0., 'progress':[], 'cancel_requested':False, 'empty_acceptances':[]}
        jobs[identifier] = job
        persist(job)
        pool.submit(run_job, identifier)
    return {'id':identifier}

def run_job(identifier):
    job = jobs[identifier]; start = time.monotonic(); seen = set(); rng = np.random.RandomState(job['seed'])
    with lock: job.update(state='running', message='Sampling original generator')
    try:
        while job['attempted'] < job['settings']['max_attempts'] and job['accepted'] < job['settings']['count']:
            if job['cancel_requested']: break
            if time.monotonic()-start >= job['settings']['timeout_seconds']: break
            try:
                mol, raw = engine.sample(rng)
            except (ValueError, RuntimeError) as e:
                # Model failures must not be silently reported as chemically invalid samples.
                raise RuntimeError('Inference or graph conversion failed') from e
            record = None
            empty_accepted = (mol is not None and Chem.MolToSmiles(mol) == '' and
                              job['settings']['selection'] == 'notebook_gallery' and
                              '' not in engine.reference and '' not in seen)
            if mol is not None and Chem.MolToSmiles(mol) != '':
                smi = Chem.MolToSmiles(mol)
                record = molecule_record(mol, raw, job['attempted'], engine, smi in seen)
                if job['settings']['selection'] == 'notebook_gallery':
                    record['accepted'] = not record['duplicate'] and bool(record['novel'])
                else: record['accepted'] = True
                seen.add(smi)
            with lock:
                job['attempted'] += 1
                if record:
                    job['results'].append(record)
                    job['accepted'] += int(record['accepted'])
                if empty_accepted:
                    # The notebook gallery checks mol is not None, not valid_lambda.
                    # Preserve its empty-molecule acceptance without inventing a drawing.
                    seen.add('')
                    job['accepted'] += 1
                    job['empty_acceptances'].append({'attempt':job['attempted']-1, 'smiles':'', 'raw':raw})
                job['elapsed_seconds'] = round(time.monotonic()-start,3)
                job['progress'].append({'attempted':job['attempted'], 'accepted':job['accepted'], 'seconds':job['elapsed_seconds']})
                if job['attempted'] % 10 == 0: persist(job)
        with lock:
            if job['cancel_requested']: job.update(state='cancelled', message='Cancelled. Completed attempts and partial results retained.')
            elif job['accepted'] >= job['settings']['count']: job.update(state='completed', message='Requested count reached.')
            else: job.update(state='partial', message='Attempt or time limit reached. Partial results retained; no extra filtering was applied.')
            if job['empty_acceptances']:
                job['message'] += f" Original gallery rule accepted {len(job['empty_acceptances'])} empty molecule(s); retained in run metadata, excluded from valid structures and validity counts."
    except Exception:
        log.exception('Generation failed for job %s',identifier)
        with lock: job.update(state='failed', message='Generation failed. Partial results retained. Check backend logs and model compatibility.')
    finally:
        with lock:
            job['elapsed_seconds'] = round(time.monotonic()-start,3)
            persist(job)

@app.post('/jobs/{identifier}/cancel')
def cancel(identifier: str):
    with lock:
        job = get_job(identifier)
        if job['state'] in ['queued','running']: job['cancel_requested'] = True
        return {'id':identifier,'cancel_requested':job['cancel_requested'],'state':job['state']}

@app.delete('/jobs/{identifier}', status_code=204)
def delete_job(identifier: str):
    with lock:
        job = get_job(identifier)
        if job['state'] in ['queued','running']: raise HTTPException(409, 'Cancel the job and wait for completion before deleting.')
        (DATA / (job['id']+'.json')).unlink(missing_ok=True)
        del jobs[identifier]

@app.get('/jobs/{identifier}/analytics', response_model=AnalyticsResponse)
def stats(identifier: str):
    with lock: return analytics(get_job(identifier))

def filtered(job, connected, unique, qed_min, qed_max, accepted_only):
    rows = job['results']
    return [r for r in rows if (not connected or r['connected']) and (not unique or not r['duplicate'])
            and (not accepted_only or r['accepted']) and ((qed_min is None and qed_max is None) or
            (r['metrics']['qed'] is not None and (qed_min is None or r['metrics']['qed'] >= qed_min) and (qed_max is None or r['metrics']['qed'] <= qed_max)))]

@app.get('/jobs/{identifier}/molecules/{molecule_id}/structure')
def structure(identifier: str, molecule_id: int, format: Literal['svg','png']='svg'):
    with lock:
        record = next((r for r in get_job(identifier)['results'] if r['id']==molecule_id),None)
        if record is None: raise HTTPException(404, 'Molecule not found')
    return Response(draw(record['molblock'], format), media_type='image/svg+xml' if format=='svg' else 'image/png',
                    headers={'Content-Disposition':f'inline; filename="molecule-{molecule_id}.{format}"'})

@app.get('/jobs/{identifier}/export')
def export(identifier: str, format: Literal['json','csv','sdf']='json', connected: bool=False, unique: bool=False,
           qed_min: float | None=Query(None, ge=0, le=1), qed_max: float | None=Query(None, ge=0, le=1), accepted_only: bool=False):
    if qed_min is not None and qed_max is not None and qed_min > qed_max: raise HTTPException(422, 'QED minimum exceeds maximum')
    with lock: job = copy.deepcopy(get_job(identifier))
    rows = filtered(job,connected,unique,qed_min,qed_max,accepted_only)
    metadata = {k:v for k,v in job.items() if k not in ['results','progress']}
    metadata['definitions'] = DEFINITIONS
    metadata['display_filters'] = {'connected':connected,'unique':unique,'qed_min':qed_min,'qed_max':qed_max,'accepted_only':accepted_only}
    metadata['exported_count'] = len(rows)
    if format=='json':
        output = json.dumps({'metadata':metadata,'results':rows},allow_nan=False,indent=2); mime='application/json'
    elif format=='csv':
        f=io.StringIO(newline=''); fields=['id','smiles','connected','duplicate','novel','accepted','qed','logp','sa','np','drug_candidate','molecular_weight','run_metadata']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in rows: writer.writerow({**{k:r[k] for k in ['id','smiles','connected','duplicate','novel','accepted']},**r['metrics'],'run_metadata':json.dumps(metadata)})
        if not rows: writer.writerow({'run_metadata':json.dumps(metadata)})
        output=f.getvalue(); mime='text/csv'
    else:
        f=io.StringIO(); writer=Chem.SDWriter(f)
        for r in rows:
            mol=Chem.MolFromMolBlock(r['molblock']); mol.SetProp('_Name',f"molecule-{r['id']}")
            mol.SetProp('canonical_smiles',r['smiles']); mol.SetProp('run_metadata',json.dumps(metadata))
            for k,v in r['metrics'].items(): mol.SetProp(k,'unavailable' if v is None else str(v))
            writer.write(mol)
        writer.close(); output=f.getvalue(); mime='chemical/x-mdl-sdfile'
    return Response(output,media_type=mime,headers={'Content-Disposition':f'attachment; filename="{identifier}.{format}"'})

@app.get('/jobs/{identifier}/analytics.csv')
def analytics_csv(identifier: str):
    with lock:
        job=copy.deepcopy(get_job(identifier)); a=analytics(job)
    f=io.StringIO(newline=''); w=csv.writer(f); w.writerow(['section','metric','x','value','population','definition'])
    for k,v in a['counts'].items(): w.writerow(['counts',k,'',v,a['population'],DEFINITIONS.get(k,'')])
    for k,v in a['rates'].items(): w.writerow(['rates',k,'',v,a['population'],DEFINITIONS.get(k,'')])
    for k,v in a['properties'].items():
        for p in v['histogram']: w.writerow(['histogram',k,p['bin'],p['count'],a['population'],DEFINITIONS[k]])
    for key in ['atom_counts','bond_types']:
        for p in a[key]: w.writerow([key,key,p['bin'],p['count'],a['population'],''])
    for p in a['scatter']: w.writerow(['scatter','QED versus logP',p['logp'],p['qed'],a['population'],f"molecule {p['id']}"])
    for p in job['progress']: w.writerow(['progress','accepted',p['attempted'],p['accepted'],'all attempts',f"elapsed seconds: {p['seconds']}"])
    return Response(f.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="analytics.csv"'})

@app.get('/training-history.csv')
def history_csv():
    data=read_history(); f=io.StringIO(newline=''); w=csv.writer(f); w.writerow(['source','metric','axis','x','value'])
    for series in data['series']:
        for p in series['points']: w.writerow([data['source'],series['metric'],series['axis'],p['x'],p['value']])
    return Response(f.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="training-history.csv"'})
