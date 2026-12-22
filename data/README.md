# Results storage

Local development writes one JSON file per job here when `DATA_DIR` points here. Compose uses the persistent `results` volume instead. Jobs include structures, raw tensors for valid attempts, settings, resource hashes, progress, and environment versions. Invalid attempts contribute to denominators but their raw tensors are not retained.

Active jobs interrupted by a restart are marked interrupted. Results remain exportable. Limit: 100 saved jobs, one active job, 2,000 attempts per job, 100 accepted outputs. Export then delete old jobs using the UI or DELETE endpoint. Back up the volume; do not run multiple Uvicorn workers or backend replicas against this store. The deployment is a single research workspace, not a multi-tenant service.
