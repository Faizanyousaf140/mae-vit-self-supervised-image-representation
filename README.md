# Masked Autoencoder / ViT

Self-supervised visual representation learning through masked-patch reconstruction. The model was implemented from scratch in PyTorch and trained on TinyImageNet.

[Open the trained-model demo](https://faizan11112-ddpm-face-generator.hf.space/mae/) · [Streamlit entry](https://mae-vit-self-supervised-image-representation.streamlit.app/) · [Project write-up](https://medium.com/@faizanyousaf140/seeing-the-unseen-learning-image-representations-with-masked-autoencoders-90c458ae155f)

## What runs now

The public demo uses the owner's supplied **epoch-28 checkpoint** with the exact encoder/decoder definitions recovered from the original training notebook. It performs model inference rather than the previous mean-fill fallback. The checkpoint is verified by SHA-256 and loaded strictly, including handling the original DataParallel key prefix.

The Streamlit app is a lightweight entry page that embeds the working Gradio interface. Keeping inference on the shared CPU host avoids loading a roughly 431 MB checkpoint into a separate small Streamlit instance. No additional Hugging Face CPU allocation is required.

## Architecture

| Component | Configuration |
| --- | --- |
| Input | 224 × 224 RGB |
| Patch size | 16 × 16; 196 patches |
| Default mask | 75%; 49 visible, 147 masked patches |
| Encoder | 768 dimensions, 12 blocks, 12 attention heads |
| Decoder | 384 dimensions, 12 blocks, 6 attention heads |
| Position encoding | Fixed 2D sinusoidal embeddings |
| Training objective | MSE on per-patch-normalized masked targets |

`model.py` contains the original patch embedding, self-attention, MLP, transformer blocks, encoder, decoder, masking and patchification utilities. Only model definitions were extracted; private notebook outputs, training data and credentials are not included. The small factory change for positional embeddings supports memory-efficient meta-device checkpoint loading without changing their numerical values.

## Inference and score interpretation

Upload an image, select a mask ratio from 10% to 90%, and compare the original, masked input and trained-model reconstruction. The demo reports PSNR/SSIM for that one image.

As in the training notebook's visualization, decoder outputs are converted back from normalized patch space using source-image patch statistics. These conditional visualization scores are **not a blind missing-pixel recovery benchmark**. No dataset-level evaluation was rerun during the deployment repair; previous approximate README scores are not presented as independently verified results.

Working inference source, checkpoint metadata and checksum:

- [Gradio app](https://huggingface.co/spaces/Faizan11112/ddpm-face-generator/blob/main/apps/mae/app.py)
- [Model definitions](https://huggingface.co/spaces/Faizan11112/ddpm-face-generator/blob/main/apps/mae/model.py)
- [Checkpoint metadata](https://huggingface.co/spaces/Faizan11112/ddpm-face-generator/blob/main/mae-checkpoint.json)
- [Trained checkpoint](https://huggingface.co/spaces/Faizan11112/ddpm-face-generator/resolve/25ad4402418e612c7c48727f24238a5348a5d5a6/models/mae_epoch_28.pth)

## Run the entry page locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

This displays the hosted model interface and needs an internet connection. To study the PyTorch model definitions separately, use Python 3.11 and `pip install -r requirements-model.txt`. The full training notebook and dataset are not bundled in this repository.

## Verification

The repaired hosted app loaded the strict epoch-28 checkpoint, processed a test photograph, masked 147/196 patches, and returned three valid 224 × 224 images with finite per-image PSNR/SSIM. This is an inference smoke test, not a reproduction of training metrics.
