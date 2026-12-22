# Molecular Studio

A standalone Next.js + FastAPI research application for **Small Molecular Graph Generation for Drug Discovery**. All model inference and scientific calculations run in Python (PyTorch/RDKit). No demo results, substitute model, training run, or fabricated history are included.

## Current artifact status

The existing local notebook was inspected in full before implementation. Its source code is preserved in `docs/notebook-code.txt`, with source URL, notebook metadata and SHA-256 in `docs/provenance.json`. The live Colab URL was not retrievable; the local copy has not been independently verified against its current cloud revision.

The notebook's saved install output records PyTorch **2.14.1+cu130**, RDKit **2026.9.3**, and NumPy **2.4.6** under Python 3.13. Scientific-library pins match those versions, with the CPU PyTorch build used for the default deployment. This standalone deployment uses Python 3.12; exact equivalence across the notebook's CUDA/Python environment and this CPU environment remains unverified without the checkpoint and fixed-latent checks. The relevant saved output is preserved in `docs/notebook-runtime-evidence.txt`.

**Not supplied:** `GraphGAN_best.ckpt`, original `SMILES`, `SA_score.pkl.gz`, `NP_score.pkl.gz`, and CSV/TensorBoard training logs. The UI and API work in this state, but generation stays disabled. Add artifacts as described in `artifacts/README.md` and logs as described in `logs/README.md`. No trained-checkpoint equivalence claim is made until the checkpoint test passes.

## Start with Docker

Requirements: Docker Engine/Desktop with Compose v2, a Docker-capable machine and network access for the initial dependency build. The default image is CPU-only.

```sh
cp .env.example .env
# Add original resources under artifacts/ and optional logs under logs/.
docker compose up --build -d
docker compose logs -f backend
```

PowerShell uses `Copy-Item .env.example .env`. Open http://localhost:3000 and select **Model status**. Without a checkpoint, an operationally healthy backend returns readiness HTTP 503 and generation HTTP 503, with recovery instructions. The frontend still starts because Compose checks operational health, not checkpoint readiness.

- API documentation: http://localhost:3000/api/docs
- Operational health: http://localhost:3000/api/health
- Inference readiness: http://localhost:3000/api/readiness
- After adding/replacing artifacts: `docker compose restart backend`.
- Results persist in the `results` Docker volume; stopping/restarting containers retains them. Do not use `down -v` unless intentionally deleting stored runs.

## Local development

Use Python 3.12 and Node.js 22+ (Node 26 was used for the local frontend build). From the repository root:

```sh
python -m venv .venv
# POSIX: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
# Defaults resolve artifact/log/data paths relative to repository root.
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In another terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:3000. Next proxies `/api` to `http://127.0.0.1:8000`. `BACKEND_URL` changes the server-side proxy destination and is evaluated at build time in production. `NEXT_PUBLIC_API_URL` changes the browser API base and is also a build-time setting. It must contain only a public address, never a secret. When hosting frontend and backend separately, use an HTTPS backend URL, configure explicit backend `CORS_ORIGINS`, and provide authentication at that backend ingress. Keep the Python service on a real server; static frontend hosting cannot run it.

Environment options: `ARTIFACT_DIR`, `DATA_DIR`, `TRAINING_HISTORY`, `DEVICE` (`cpu`, `cuda`, or `auto`), `CORS_ORIGINS`, `OMP_NUM_THREADS`, and `ROOT_PATH` (default `/api` for the proxy). Local tools do not automatically load `.env`; set shell variables as needed. Compose reads it automatically.

## Deploy to a Docker-capable server

1. Provision a Linux Docker server and copy this repository there. Put original artifacts and optional logs in their documented directories; never commit them.
2. Point the domain's A/AAAA DNS records to the server. Permit TCP 80/443 and UDP 443, keep port 8000 private. Port 3000 binds to loopback only.
3. Set `DOMAIN` and `CORS_ORIGINS=https://your-domain` in `.env`.
4. Generate a password hash interactively with `docker run --rm -it caddy:2.10.0-alpine caddy hash-password`. Set `RESEARCH_USER` and the returned `RESEARCH_PASSWORD_HASH` in `.env`. Put the hash in single quotes so Compose preserves literal `$` characters. This private research deployment requires authentication for both UI and API.
5. Run `docker compose --profile production up --build -d`. Caddy obtains and renews HTTPS certificates automatically. Check `docker compose logs caddy backend` and visit your HTTPS domain.
6. Verify health, readiness, one fixed-seed run, exports, cancellation, and the checkpoint equivalence test before treating the deployment as validated. Back up the results volume and keep original artifact hashes.

This is a single shared research workspace. It has one worker, one active generation job, up to 100 saved jobs, and persistent JSON snapshots. There is no per-user isolation. Do not start multiple Uvicorn workers or replicas against the same store. A multi-tenant deployment needs an authenticated job database, per-user authorization and a queue before scaling.

## Scientific behavior and limits

- `backend/app/original.py` contains verbatim extracted model classes, mappings, graph conversion and metric formulas. Generator: 169-dimensional Gaussian latent input; 9 slots; C/N/O/F/padding; single/double/triple/aromatic/no-bond channels. Discriminator is retained, and loaded/validated when present in the checkpoint; it is not used to invent generation scores.
- Weights are loaded strictly once at startup, with `weights_only=True`; inference uses evaluation and inference modes. No retraining, dropout change, architecture replacement, canonicalization before conversion, or post-inference chemistry repair is performed.
- One-sample inference matches the notebook's actual inference dataset length (one), despite its configured batch size of 50. A per-job NumPy `RandomState` reproduces the notebook's Gaussian sampling algorithm without sharing global RNG state. The job seed resets that stream; it is not equivalent to a notebook training seed after unknown intervening random draws. Exact equivalence is tested on fixed latent tensors, same weights/device/runtime.
- Argmax, one-hot conversion, adjacency diagonal removal, isolated/padding node removal, bond insertion and sanitization preserve notebook operations. Final-to-raw index mapping and original latent/probability/discrete tensors are returned for valid outputs. Connectivity is read from the actual RDKit molecule before canonical SMILES can reorder atoms.
- All-valid mode retains every nonempty sanitized output, including duplicate and disconnected molecules. Notebook-gallery mode adds the original reference-membership and unique-selection rules. No connectedness, QED, or drug-score rejection is applied by inference. Display filters and matching exports are separate.
- Edge case preserved: the notebook's gallery loop rejects `None` but can accept an empty sanitized molecule if the reference excludes the empty string. Gallery mode retains such acceptance in `empty_acceptances` (with tensors) and the accepted count, and explains it in the job message. Empty molecules are not drawn or counted as notebook-valid structures. Their metadata is included in JSON/CSV run exports; an empty SDF has no molecule on which to attach metadata. All-valid mode follows `valid_lambda`, so it rejects empty outputs as its explicit acceptance rule.
- Attempts are capped at 2,000, accepted count at 100, and duration at 300 seconds. Default: 12 outputs, 500 attempts, 120 seconds. Timeouts/cancellation are cooperative **between samples**; an in-progress PyTorch/RDKit call is not forcibly interrupted. A process watchdog is needed for hard-kill GPU failure isolation.
- Validity is nonempty sanitized molecules / attempts. Connected validity uses the notebook special predicate (no `*`, no `.`, nonempty) / attempts. Unique ratio is distinct SMILES / valid attempts. Novelty uses exact original string membership / valid attempts. Reference strings are not silently canonicalized. Empty denominators produce null; missing metrics produce null, never zero.
- Histograms, scatter plots, atom counts and bond totals describe all valid attempts, including duplicates and results not accepted by gallery mode. Charts are not silently changed by gallery display filters. Histogram bins include their exact bounds in API data; NumPy includes the rightmost endpoint in the last bin. Missing values are excluded and counted explicitly. No overlapping-category pie chart is used.
- QED is drug-likeness. Calculated logP is not measured solubility. The drug-candidate formula is the original heuristic, not a probability of success. Generated structures are research outputs, not validated medicines.
- Original diversity scoring is preserved in the source but not exposed as a new-run score: it depends on sampling 100 reference entries and would require explicit reference/RNG provenance. Original per-molecule `unique_scores` also remains in source; the dashboard uses the notebook's distinct-count `unique_total_score` definition, not that clipped per-molecule heuristic.
- CSV logs or one selected TensorBoard file provide real historical curves. No inferred checkpoint marker or reconstructed losses are shown. Notebook output images are not treated as log data.

## Exports and API

- `GET /health`, `/readiness`, `/model-status`, `/definitions`
- `POST /generate`: `{count, seed?, max_attempts, timeout_seconds, selection}` → job ID
- `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}`
- `GET /jobs/{id}/analytics`, `/jobs/{id}/analytics.csv`
- `GET /jobs/{id}/molecules/{molecule_id}/structure?format=svg|png`
- `GET /jobs/{id}/export?format=json|csv|sdf`: supports `connected`, `unique`, `accepted_only`, `qed_min`, `qed_max`, matching display filters
- `GET /training-history`, `/training-history.csv`

JSON exports include tensors and metadata. CSV repeats run metadata/definitions per molecule, with one metadata-only row for an empty result. SDF stores molecular properties and run metadata on each molecule; an empty SDF is empty (use JSON to retain empty-run metadata). RDKit structure exports are SVG/PNG. Charts export SVG/PNG and backend data CSV; interactive graph exports PNG. Missing numeric CSV fields are blank, SDF fields say `unavailable`, JSON fields are null.

## Verification

```sh
# From repository root, in the Python environment:
python -m pytest backend/tests -q
# pytest.ini configures the backend import path.
cd frontend
npm run typecheck
npm run build
npm audit
```

Tests use explicitly synthetic fixture molecules and temporary random weights only inside tests; none are displayed by the application. They verify extraction parity, graph mapping, fragments, missing data, counts, exports, request validation, cancellation, bounded attempts, time limits and history parsing. The supplied-checkpoint fixed-latent test skips explicitly until `GraphGAN_best.ckpt` is present. See `docs/VERIFICATION.md` for measured results and remaining limits.

`frontend/package-lock.json` locks frontend dependencies. `backend/requirements.lock` is a fully resolved Linux/Python 3.12 CPU lock used by Docker; `requirements.txt` lists the direct pins for local development. The Dockerfile installs the CPU PyTorch wheel from its official index before the remaining locked packages. The Linux lock was resolved but not executed on this Windows host.

## Capacity

The supplied Docker resource configuration (2 CPU cores, backend 4 GiB memory cap) is an **initial deployment configuration, not a measured requirement**. No trained-checkpoint workload was available for throughput or peak-memory measurement. Frontend build and test measurements are documented separately. Start with a server providing enough memory for OS, frontend build, backend and Docker; measure real peak RSS/VRAM and latency with the actual checkpoint before sizing production.

GPU is supported by the Python code when CUDA-capable PyTorch is installed. The default image is CPU-only and setting `DEVICE=cuda` alone will not add CUDA. For GPU deployment, build a matching PyTorch CUDA runtime image, install the same pinned Python dependencies, configure NVIDIA Container Toolkit/device reservations, and rerun fixed-latent tests on that device. GPU image build, VRAM requirements and cross-device numerical equivalence are unverified.
