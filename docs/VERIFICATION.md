# Verification record

Verified on 15 December 2026, Windows host. Source delivery is a standalone project; it has not been deployed to an external server.

## Frontend

- `npm run build`: passed, Next.js 16.5.1 production webpack build, TypeScript validation and prerendering.
- `npm run typecheck`: passed after the application implementation.
- `npm audit`: zero reported vulnerabilities after updating PostCSS to 8.5.35. Recharts is pinned to 3.11.3.
- `npm run start`: standalone startup succeeded; HTTP GET returned 200. Docker uses the same generated standalone server and copies its static assets explicitly.
- Desktop visual inspection: workspace, missing-backend error, disabled generation, and training-history empty state inspected in the in-app browser.
- Mobile inspection: requested 390 × 844 viewport; effective content width 375 pixels (scrollbar excluded). Document scroll width equaled client width (375), with no page-level horizontal overflow. Navigation has its own horizontal scroll.
- Connected browser inspection: frontend fetched actual model status from FastAPI, displayed all four missing artifacts and their exact supply paths, and kept generation disabled. Frontend proxy status and OpenAPI endpoints returned 200.
- Real generated-results UI, interactive graph selection with model outputs, chart image downloads and GPU outputs could not be verified end to end without the original checkpoint. There are no fake live results in the application.

## Backend

Final runtime used for tests: Python 3.12.16, PyTorch 2.14.1+cpu, RDKit 2026.9.3, NumPy 2.4.6, FastAPI 0.115.12, pytest 8.3.5. Scientific package versions match those recorded in the notebook's installation output, with CPU rather than CUDA PyTorch. `uv pip check` reported all 40 installed packages compatible.

Final complete suite: **12 passed, 1 skipped** in **44.08 seconds**, after aligning scientific package versions with the notebook. Test duration includes imports and is not a model throughput measurement. The sole warning is an upstream Starlette TestClient deprecation of an AnyIO alias; tests passed.

Passing checks:

- Verbatim notebook generator and discriminator versus extracted classes, with fixed latent inputs and temporary test-only random weights: exact tensor equality.
- Original graph conversion and discretization, including isolated-atom removal, padding, disconnected fragments, single/double/triple/aromatic inputs and final-to-raw slot mappings.
- Strict checkpoint key/shape loading using temporary test weights, evaluation mode, SHA-256 generation, and rejection of incompatible weights.
- RDKit SVG and PNG rendering and atom/bond graph contents for explicitly synthetic test fixtures.
- Validity, connected validity, uniqueness, duplicates, histogram totals and unavailable metrics.
- Missing checkpoint/resources/logs, invalid request types/ranges, unknown jobs and resource recovery messages.
- Background job completion, attempt bounds, time bounds, cancellation, concurrency rejection and original gallery-reference dependency.
- The notebook-gallery empty-molecule acceptance edge case, retained in metadata but excluded from valid structure counts.
- JSON/CSV/SDF export contents, matching display filters, retained seed/definitions, analytics CSV, saved job snapshots and deletion.
- Sparse CSV history, finite-value filtering, exact source axes, and TensorBoard event file parsing with exact step/value preservation.

**Skipped:** supplied trained-checkpoint fixed-latent equivalence. `artifacts/GraphGAN_best.ckpt` is absent. Random test weights establish adapter mechanics, not scientific quality or correctness of an unavailable trained artifact.

## Deployment and scientific limits

- Docker CLI is not installed on this host. Docker images, Compose startup, container permissions, HTTPS issuance and Linux locked-package runtime were **not executed**. Docker configuration was reviewed, and a CPU-specific Linux dependency lock was resolved successfully. Build and test on the target Docker host before production use.
- No external deployment occurred; no domain or server was supplied. README contains a concrete Compose/Caddy HTTPS deployment path with authenticated ingress.
- CUDA/GPU inference, GPU memory, trained-checkpoint peak CPU RAM and latency were not measured. The Compose 2-CPU / 4-GiB backend cap is an initial configuration, not a performance claim.
- The notebook recorded Python 3.13 and PyTorch 2.14.1+cu130; this standalone deployment and tests use Python 3.12 and CPU PyTorch 2.14.1. Cross-environment exact equivalence is not established. Recorded installation evidence is in `notebook-runtime-evidence.txt`.
- The live Colab URL could not be fetched. The existing local notebook copy was inspected; its SHA-256 and source URL are recorded in `provenance.json`. Equality against a later cloud revision is unverified.
- Missing original artifacts: trained checkpoint, `SMILES` reference, `SA_score.pkl.gz`, `NP_score.pkl.gz`, and original CSV/TensorBoard history. Their data-dependent features intentionally remain unavailable.

## Reproduce

From the project root, in the documented Python environment:

```sh
python -m pytest -q
```

`pytest.ini` supplies the backend module path. Add the original checkpoint before rerunning to enable the skipped test. Use the same device/runtime and fixed latent tensors when comparing with the original notebook. Preserve the original notebook/runtime versions separately if they differ from this deployment; RDKit and device differences can affect scientific outputs.

For the frontend:

```sh
cd frontend
npm ci
npm run build
npm run typecheck
npm audit
```

For deployment verification on a Docker-capable host:

```sh
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

Verify health and readiness separately, then perform a fixed-seed generation, cancellation and export smoke test with the original artifacts.
