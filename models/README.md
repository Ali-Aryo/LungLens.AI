# Model weights

Put the trained weight files from the MS2 notebook here (they're saved to the `LungLens_MS2` Drive folder). The web app looks for:

| File | Model |
| --- | --- |
| `resnet18_binary_tuned.pt` | ResNet-18, normal vs pneumonia (R2) |
| `scratch_cnn_binary_tuned.pt` | Scratch CNN, normal vs pneumonia (C3) |
| `resnet18_stage2.pt` | ResNet-18, normal / bacterial / viral |
| `scratch_cnn_stage2.pt` | Scratch CNN, normal / bacterial / viral |

These are `state_dict`s saved with `torch.save(model.state_dict(), ...)`. A model whose file is missing shows up greyed out in the UI. The `.pt` files are git-ignored, so share them through Drive rather than committing them.

To keep the weights somewhere else, set `LUNGLENS_MODELS_DIR=/path/to/folder` before starting the server.
