# Training history

Supply the existing Lightning `metrics.csv` here. It must have `step` or `epoch` plus numeric metrics such as `train_generator_loss`, `train_discriminator_loss`, `val_valid`, `val_unique`, or `val_drug_candidate`.

Sparse rows are supported: each series uses only its actual finite values, sorted on its source axis. Step is preferred when both step and epoch exist. For explicitly exported epoch history, omit step and retain epoch. Duplicate x values remain, rather than averaging or inventing points.

For TensorBoard, set `TRAINING_HISTORY=/logs/events.out.tfevents...` to one original event file. Select one run/file explicitly; files from different runs are never merged. No checkpoint marker is shown because run correspondence has not been established. No training logs were supplied.
