# Original model artifacts

Place your trusted original files here; this directory is mounted read-only into the backend and excluded from Git and frontend Docker builds.

| File | Required for | Current state |
| --- | --- | --- |
| `GraphGAN_best.ckpt` | All generation | Not supplied |
| `smiles.txt` | Novelty, notebook-gallery acceptance, drug-candidate heuristic | Not supplied; export original `SMILES` one string per line, without recanonicalization |
| `SA_score.pkl.gz` | Original SA score and drug-candidate heuristic | Not supplied |
| `NP_score.pkl.gz` | Original natural-product score | Not supplied |

Checkpoint loading accepts the original Lightning dictionary (`state_dict` with `_generator.*` and `_discriminator.*`) or an exact generator-only state dictionary. Keys and shapes are checked strictly. It uses `torch.load(weights_only=True)` and never falls back to arbitrary pickle loading. If a full Lightning checkpoint contains unsupported training metadata, export only its `state_dict` in your trusted original environment with `torch.save(checkpoint['state_dict'], 'GraphGAN_best.ckpt')`. Do not convert or load unknown checkpoints with unsafe pickle options. This changes the container, not tensors.

The original scoring files use pickle; only mount trusted copies from your notebook. These files cannot be uploaded through the app. Adding or replacing any artifact requires a backend restart. Resource SHA-256 hashes are recorded with jobs.
