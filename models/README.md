# Model files

Put the trained model files here; they're git-ignored, so get them from the Drive (`Assets + Weights`). The web app looks for:

| File | Model |
| --- | --- |
| `resnet18_stage2.pt` | ResNet-18, normal / bacterial / viral |
| `scratch_cnn_stage2.pt` | Scratch CNN, normal / bacterial / viral |
| `resnet18_binary_tuned.pt` | ResNet-18, normal vs pneumonia (R2) |
| `scratch_cnn_binary_tuned.pt` | Scratch CNN, normal vs pneumonia (C3) |
| `knn_train.npz` | Training images for both KNN models (k=9 and k=3), made by `python -m app.build_knn_data` |

The `.pt` files are `state_dict`s saved with `torch.save(model.state_dict(), ...)`. If Drive renamed a file to `Copy of ...`, remove that part. A model whose file is missing shows up greyed out in the UI.

To keep these files somewhere else, set `LUNGLENS_MODELS_DIR=/path/to/folder` before starting the server.
