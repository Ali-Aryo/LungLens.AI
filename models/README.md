# Model files

The trained `.pt` weights are included in the repo. The KNN `.npz` files are git-ignored (too large for GitHub); build them with `python -m app.build_knn_data` if you want the KNN models.

| File | Model set | Model |
| --- | --- | --- |
| `resnet18_stage3.pt` | Final (4 classes) | ResNet-18 |
| `scratch_cnn_stage3.pt` | Final (4 classes) | Scratch CNN |
| `knn_train_stage3.npz` | Final (4 classes) | KNN (k=9) training images, from `python -m app.build_knn_data --stage 3` |
| `resnet18_stage2.pt` | Milestone 2 (3 classes) | ResNet-18 |
| `scratch_cnn_stage2.pt` | Milestone 2 (3 classes) | Scratch CNN |
| `resnet18_binary_tuned.pt` | Milestone 2 (2 classes, tuned) | ResNet-18 (R2) |
| `scratch_cnn_binary_tuned.pt` | Milestone 2 (2 classes, tuned) | Scratch CNN (C3) |
| `resnet18_m1.pt` | Milestone 1 (2 classes) | ResNet-18 |
| `scratch_cnn_m1.pt` | Milestone 1 (2 classes) | Scratch CNN |
| `knn_train.npz` | Milestones 1 and 2 | All milestone KNNs' training images, from `python -m app.build_knn_data` |

The `.pt` files are `state_dict`s saved with `torch.save(model.state_dict(), ...)`. A model whose file is missing shows up greyed out in the UI.

To keep these files somewhere else, set `LUNGLENS_MODELS_DIR=/path/to/folder` before starting the server.
