# Molecular Studio — AI-Based Molecular Graph Generation for Drug Discovery

Molecular Studio is a full-stack research application for generating and analyzing small molecular structures using a trained **Graph Generative Adversarial Network (GraphGAN)**. It combines a Next.js frontend with a Python/FastAPI backend, PyTorch model inference, and RDKit-based molecular analysis.

The application provides an interactive environment for exploring generated molecules, inspecting molecular graphs and properties, evaluating generation quality, and exporting research results.

> Research use only. Generated molecules are computational research outputs, not approved medicines or experimentally validated drug candidates.

## Project Objective

Conventional drug discovery involves exploring a large chemical search space to identify potentially useful molecular structures. Molecular Studio demonstrates how generative machine learning can support this early research stage by generating candidate molecular graphs and evaluating computational properties.

The web application integrates the model architecture and scientific calculations extracted from the original research notebook. Inference uses the supplied trained checkpoint; it does not train a new model during application use.

## Key Features

- **AI-based molecule generation:** Generate small molecular graphs using a trained GraphGAN checkpoint.
- **Interactive molecular visualization:** Explore molecular structures, atoms, bonds, disconnected components and original graph tensors.
- **SMILES representation:** View generated molecular structures as canonical SMILES strings.
- **Molecular property analysis:** Calculate QED, logP, molecular weight, synthetic accessibility, natural product scores and the original notebook's drug-candidate heuristic.
- **Generation analytics:** Evaluate validity, connected validity, uniqueness and reference-relative novelty, and inspect property distributions.
- **Controlled generation:** Configure output count, random seed, attempt limit, timeout and selection mode.
- **Job management:** Track generation progress, cancel running jobs and revisit saved generation results.
- **Research exports:** Download JSON, CSV, SDF and SVG/PNG molecular structure files.
- **Training history:** Display original CSV or TensorBoard training metrics when corresponding logs are supplied.
- **Model status:** Inspect loaded resources, inference device, readiness and checkpoint identity.
- **Deployment support:** Run locally or with Docker Compose; CPU inference is the default container configuration.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | Next.js, React.js, TypeScript, Tailwind CSS |
| Backend | Python 3.12, FastAPI, Uvicorn, Pydantic |
| Machine learning | PyTorch, GraphGAN |
| Cheminformatics | RDKit, SMILES |
| Numerical computing | NumPy |
| Molecular graph visualization | Cytoscape.js |
| Analytical charts | Recharts |
| Training history | TensorBoard, CSV |
| Data storage | Persistent JSON job snapshots |
| Testing | Pytest, HTTPX, TypeScript type checking |
| Deployment | Docker, Docker Compose, Caddy |

Frontend and backend dependency versions are specified in [frontend/package.json](frontend/package.json), [backend/requirements.txt](backend/requirements.txt) and their lock files.

## System Architecture

```mermaid
flowchart TD
    U[Researcher] --> UI[Next.js Research Interface]
    UI <-->|REST API / JSON| API[FastAPI Backend]
    API --> ML[PyTorch GraphGAN Inference]
    CK[(Trained Checkpoint)] --> ML
    ML --> MC[RDKit Molecular Conversion]
    MC --> EV[Molecular Evaluation and Analytics]
    REF[(Reference SMILES and Scoring Resources)] --> EV
    EV --> API
    API <--> DB[(JSON Job History)]
    API --> EX[Research Exports]
    API --> UI
```

All model inference and chemistry calculations take place in Python. The frontend handles interaction, visualization and communication with the API.

## GraphGAN Methodology

A GraphGAN generates molecules as graphs, where nodes represent atoms and edges represent chemical bonds.

- **Generator:** Produces molecular adjacency and atom-feature probabilities from a random latent input.
- **Discriminator:** During model training, distinguishes real molecular graphs from generated ones. The original architecture is retained; the application does not use the discriminator to invent molecular property scores.
- **Inference:** Loads the existing trained weights and runs the generator in evaluation mode without retraining.
- **Graph conversion:** Converts predicted probabilities to discrete atom and bond representations and uses RDKit to construct and sanitize molecules.

### Model Configuration

| Parameter | Value |
| --- | --- |
| Latent input dimension | 169 |
| Maximum atom slots | 9 |
| Atom channels | Carbon, Nitrogen, Oxygen, Fluorine, Padding |
| Bond channels | Single, Double, Triple, Aromatic, No bond |
| Adjacency probability tensor | 5 × 9 × 9 |
| Atom-feature probability tensor | 9 × 5 |

### Molecular Generation Workflow

```mermaid
flowchart TD
    A[Sample a latent vector] --> B[Trained GraphGAN generator]
    B --> C[Atom and bond probability tensors]
    C --> D[Discretize predictions and build molecular graph]
    D --> E[RDKit sanitization and validation]
    E --> F{Nonempty valid molecule?}
    F -->|Yes| G[Calculate molecular properties]
    G --> H[Visualize and analyze results]
    H --> I[Save or export results]
    F -->|No| J[Record unsuccessful attempt]
```

The engine exposes two selection modes:

- **All-valid:** Retains all nonempty sanitized structures, including duplicate and disconnected outputs.
- **Notebook-gallery:** Applies the original notebook's reference-membership and unique-selection rules. The original edge case involving empty accepted structures is recorded separately rather than illustrated as a valid molecule.

Display filters do not change the underlying generation analytics. Molecular scoring and visualization are separate from the generator's acceptance criteria.

## Molecular Evaluation Metrics

| Metric | Meaning |
| --- | --- |
| Validity | Proportion of attempted samples that produce nonempty, sanitized molecules. |
| Connected validity | Proportion of attempts meeting the notebook's connected-validity predicate. |
| Uniqueness | Distinct canonical SMILES divided by the number of valid attempts. |
| Novelty | Proportion of valid results absent from the exact supplied reference SMILES strings. |
| QED | A computational estimate of drug-likeness, from 0 to 1. |
| logP | Calculated octanol/water partition coefficient; not measured solubility. |
| Molecular weight | Calculated average molecular weight in g/mol. |
| SA score | Synthetic accessibility estimate; lower values indicate easier predicted synthesis. |
| NP score | Original notebook's natural-product-likeness score. |
| Drug-candidate score | Original notebook heuristic combining calculated properties and novelty; not a probability of therapeutic success. |

Missing or undefined metrics are represented as unavailable rather than fabricated values. The notebook's original diversity formula is preserved in the source but is not presented as a new-run metric. Historical generator/discriminator losses require actual training logs.

## Trained Model and Artifacts

The required resources are included in the repository's [artifacts directory](artifacts/).

| File | Purpose | Repository status |
| --- | --- | --- |
| `GraphGAN_best.ckpt` | Trained GraphGAN checkpoint used for molecule generation | Included |
| `smiles.txt` | Reference SMILES for novelty and notebook-gallery selection | Included |
| `SA_score.pkl.gz` | Original synthetic accessibility scoring resource | Included |
| `NP_score.pkl.gz` | Original natural product scoring resource | Included |
| Training CSV / TensorBoard event files | Original model training history | Not included |

The backend checks checkpoint keys and tensor shapes and uses restricted PyTorch weights-only loading. The original scoring resources use Python pickle and must only be replaced with trusted files from the research project.

Artifact availability does not by itself guarantee successful loading or scientific equivalence. Check **Model status** after startup. If any resource is replaced, restart the backend. Resource hashes are recorded with generation metadata.

The notebook source and its provenance are preserved in the [docs directory](docs/). The archived notebook source is available in [docs/notebook-code.txt](docs/notebook-code.txt); exact equivalence with the current cloud notebook revision and the trained checkpoint must be verified separately.

## Project Structure

```text
Drug-Discovery/
├── artifacts/
│   ├── GraphGAN_best.ckpt
│   ├── NP_score.pkl.gz
│   ├── SA_score.pkl.gz
│   ├── smiles.txt
│   └── README.md
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI endpoints and generation jobs
│   │   ├── original.py      # Original model and scientific functions
│   │   ├── science.py       # Inference, molecular analysis and analytics
│   │   ├── schemas.py       # Pydantic data contracts
│   │   └── history.py       # Training history parsing
│   ├── tests/
│   ├── requirements.txt
│   ├── requirements.lock
│   └── Dockerfile
├── frontend/
│   ├── app/
│   ├── components/
│   ├── scripts/
│   ├── package.json
│   ├── package-lock.json
│   ├── next.config.ts
│   └── Dockerfile
├── data/                    # Local job data (runtime files ignored)
├── logs/                    # Optional original training logs
├── docs/                    # Notebook provenance and verification
├── deploy/                  # Deployment configuration
├── .env.example
├── .gitignore
├── docker-compose.yml
├── pytest.ini
└── README.md
```

## Local Installation

### Prerequisites

- Python 3.12
- Node.js 22 or later and npm
- Git
- A compatible PyTorch runtime and adequate memory
- An NVIDIA CUDA-compatible environment only if GPU inference is required

### 1. Clone the repository

```bash
git clone https://github.com/arisha-30/Drug-Discovery.git
cd Drug-Discovery
```

### 2. Start the backend

From the repository root, create and activate the virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

Start FastAPI from the repository root so the default relative artifact, data and log paths resolve correctly:

```bash
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Backend URL: `http://127.0.0.1:8000`

### 3. Start the frontend

Open a second terminal from the repository root.

```bash
cd frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000).

The Next.js frontend proxies requests from `/api` to the FastAPI backend by default. Confirm the checkpoint is loaded in the application's Model status section before starting generation.

### API and Model Status

Once both services are running:

| Resource | URL |
| --- | --- |
| Web application | http://127.0.0.1:3000 |
| Swagger API docs | http://127.0.0.1:3000/api/docs |
| Backend health | http://127.0.0.1:3000/api/health |
| Inference readiness | http://127.0.0.1:3000/api/readiness |
| Model and resource status | http://127.0.0.1:3000/api/model-status |

A healthy backend can still return HTTP 503 for inference readiness if the checkpoint fails to load. Check the model-status response and backend logs rather than assuming that a running API means generation is ready.

## Docker Setup

Docker Engine/Desktop with Compose v2 is required. The default backend image uses CPU PyTorch.

From the repository root, copy the environment template and start both services:

```bash
cp .env.example .env
docker compose up --build -d
docker compose logs -f backend
```

On Windows PowerShell, use `Copy-Item .env.example .env` instead of `cp`.

Open [http://localhost:3000](http://localhost:3000). The included artifact resources are mounted into the backend. Restart the backend after replacing a resource:

```bash
docker compose restart backend
```

Generation results are stored in the Docker `results` volume. Avoid `docker compose down -v` unless intentionally deleting those results.

### Environment Configuration

| Variable | Purpose |
| --- | --- |
| `ARTIFACT_DIR` | Model checkpoint and scientific resource directory |
| `DATA_DIR` | Persistent generation job directory |
| `TRAINING_HISTORY` | Optional original CSV or TensorBoard history file |
| `DEVICE` | Inference device: `cpu`, `cuda` or `auto` |
| `CORS_ORIGINS` | Allowed browser origins |
| `OMP_NUM_THREADS` | CPU thread configuration |
| `ROOT_PATH` | Backend root path for reverse proxy; default `/api` |
| `BACKEND_URL` | Next.js server-side backend proxy destination |
| `NEXT_PUBLIC_API_URL` | Public browser-side API URL, when needed |

Use [.env.example](.env.example) as a starting point. Docker Compose reads the environment file; local development may require setting variables in the shell. Public frontend variables must never include secrets.

### Production Deployment

The repository includes Docker and Caddy configuration for a private research workspace. On a Docker-capable Linux host:

1. Point the domain to the server and permit TCP 80/443 (and UDP 443 for HTTP/3). Keep the backend port 8000 private.
2. Set `DOMAIN` and `CORS_ORIGINS=https://your-domain` in `.env`.
3. Generate the research password hash interactively with `docker run --rm -it caddy:2.10.0-alpine caddy hash-password`. Configure `RESEARCH_USER` and `RESEARCH_PASSWORD_HASH` in `.env`; use single quotes around the hash so Compose preserves literal dollar signs.
4. Start the production Compose profile:

```bash
docker compose --profile production up --build -d
docker compose logs caddy backend
```

Configure authentication for the UI and API, use HTTPS, and keep the Python service private behind the reverse proxy. If hosting the frontend separately, configure the public API URL, backend ingress authentication and CORS. Static frontend hosting cannot run the Python inference service.

The default CPU container does not acquire GPU support merely by setting `DEVICE=cuda`; a matching CUDA PyTorch runtime and NVIDIA container configuration are required. Benchmark model latency and memory requirements on your actual deployment hardware.

## REST API

Paths below are backend-relative. For browser requests using the Next.js proxy, prefix them with `/api`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Operational health |
| GET | `/readiness` | Inference readiness |
| GET | `/model-status` | Checkpoint, device and resource status |
| GET | `/definitions` | Scientific metric definitions |
| POST | `/generate` | Create a generation job |
| GET | `/jobs` | List saved jobs |
| GET | `/jobs/{id}` | Job status and generated results |
| POST | `/jobs/{id}/cancel` | Request cancellation |
| DELETE | `/jobs/{id}` | Delete a saved job |
| GET | `/jobs/{id}/analytics` | Molecular property and generation analytics |
| GET | `/jobs/{id}/analytics.csv` | Download analytics CSV |
| GET | `/jobs/{id}/molecules/{molecule_id}/structure` | Molecular SVG or PNG |
| GET | `/jobs/{id}/export` | JSON, CSV or SDF results |
| GET | `/training-history` | Original training metrics |
| GET | `/training-history.csv` | Download training history CSV |

The generation request accepts `count`, optional `seed`, `max_attempts`, `timeout_seconds` and `selection`. Submission returns a job ID for asynchronous status tracking. The backend limits attempts to 2,000, accepted outputs to 100 and duration to 300 seconds. Default generation settings are 12 accepted outputs, 500 attempts and 120 seconds.

Cancellation and timeouts are cooperative between samples rather than forcibly interrupting an active scientific computation.

## Testing and Reproducibility

Run backend tests from the repository root in the configured Python environment:

```bash
python -m pytest backend/tests -q
```

Check the frontend from its directory:

```bash
cd frontend
npm run typecheck
npm run build
npm audit
```

The project includes tests for graph conversion, metrics, API behavior, generation limits, exports, history parsing and fixed-latent checkpoint equivalence. Test-only fixture molecules and synthetic weights are not served as actual research results.

See [docs/VERIFICATION.md](docs/VERIFICATION.md) for existing verification evidence. The model artifacts are now included, but the verification report may describe the earlier missing-artifact state. Rerun checkpoint loading, fixed-latent tests and an actual seeded generation job before claiming current runtime validation or exact notebook parity.

## Research Limitations

- The model generates small molecular graphs within its original nine-slot architecture.
- Novelty is relative to the supplied reference strings, not proof that a structure is unknown to all chemical databases.
- Validity, QED and other calculated properties do not establish clinical efficacy, safety, biological activity or synthesizability.
- Original training curves can only be shown when authentic training logs are supplied.
- CPU and GPU numerical equivalence, inference throughput and memory requirements depend on the actual runtime and hardware.
- The application is a single shared research workspace with one active generation job and a limited saved-job history. It is not a multi-tenant production system.
- Only share model checkpoints and scientific resources where redistribution is permitted; never publish private credentials or environment secrets.

## Documentation

- [Model artifacts](artifacts/README.md) — format and loading instructions; its earlier missing-artifact status has been superseded by the current inventory above.
- [Original notebook source](docs/notebook-code.txt)
- [Notebook provenance](docs/provenance.json)
- [Verification notes](docs/VERIFICATION.md)
- [Training history instructions](logs/README.md)
- [Frontend dependencies](frontend/package.json)
- [Backend dependencies](backend/requirements.txt)
