import streamlit as st
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T
try:
    from skimage.metrics import peak_signal_noise_ratio as compare_psnr
    from skimage.metrics import structural_similarity as compare_ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False
    def compare_psnr(a, b, data_range=255):
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        mse = np.mean((a - b) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(data_range / np.sqrt(mse))
    compare_ssim = None
import os

st.set_page_config(layout="wide", page_title="MAE Reconstruction Demo")

# Utilities: patchify / unpatchify
PATCH_SIZE = 16
IMAGE_SIZE = 224

def to_tensor(img: Image.Image):
    transform = T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE)), T.ToTensor()])
    return transform(img)

def patchify(img_tensor, patch_size=PATCH_SIZE):
    # img_tensor: C x H x W
    C, H, W = img_tensor.shape
    assert H % patch_size == 0 and W % patch_size == 0
    ph = H // patch_size
    pw = W // patch_size
    patches = img_tensor.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patches = patches.permute(1,2,0,3,4).contiguous()  # ph, pw, C, p, p
    patches = patches.view(ph*pw, C, patch_size, patch_size)
    return patches  # (num_patches, C, p, p)

def unpatchify(patches, patch_size=PATCH_SIZE, img_size=IMAGE_SIZE):
    num, C, p, _ = patches.shape
    per_row = img_size // patch_size
    patches = patches.view(per_row, per_row, C, p, p)
    patches = patches.permute(2,0,3,1,4).contiguous()
    patches = patches.view(C, img_size, img_size)
    return patches

def mask_patches(num_patches, mask_ratio):
    num_mask = int(round(num_patches * mask_ratio))
    all_idx = np.arange(num_patches)
    mask_idx = np.random.choice(all_idx, size=num_mask, replace=False)
    mask = np.zeros(num_patches, dtype=bool)
    mask[mask_idx] = True
    return mask

# Simple fallback reconstructor: mean fill of visible patches
def simple_reconstruct(patches, mask):
    visible = patches[~mask]
    if len(visible) == 0:
        fill = torch.zeros_like(patches[0])
    else:
        fill = visible.mean(dim=0)
    rec = patches.clone()
    rec[mask] = fill
    return rec

# Try to load a model (best-effort). The app uses a fallback if load fails.
import gdown

# Automatic model download settings
MODEL_PATH = os.path.join('pth', 'model_epoch_30.pth')
os.makedirs('pth', exist_ok=True)

# Replace with your Drive file ID (from the share link)
FILE_ID = "1y6qwJO3BqGPeXeNb3ppGDYkxsvLMcDrb"
URL = f"https://drive.google.com/uc?id={FILE_ID}"

model_loaded = False
model = None

# Download model automatically if not present
if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading trained MAE model (~400MB)... This may take a few minutes."):
        try:
            gdown.download(URL, MODEL_PATH, quiet=False)
        except Exception as e:
            st.warning(f"Auto-download failed: {e}")

# Try loading model
if os.path.exists(MODEL_PATH):
    try:
        ckpt = torch.load(MODEL_PATH, map_location='cpu')
        st.success("Model checkpoint is available at pth/model_epoch_30.pth")
        model_loaded = True
    except Exception as e:
        st.warning(f'Could not load checkpoint: {e}')

if os.path.exists(MODEL_PATH):
    try:
        ckpt = torch.load(MODEL_PATH, map_location='cpu')
        # If users saved state_dict directly it will be a dict of tensors
        # For safety we don't attempt strict loading here; user can replace with their model class
        st.info('Found checkpoint at pth/model_epoch_30.pth — attempting to use it (best-effort).')
        # For now: leave model None; advanced users can plug in their model code here.
        model_loaded = False
    except Exception as e:
        st.warning(f'Could not load checkpoint: {e}')

# Streamlit UI
st.title('MAE Reconstruction — Upload & Reconstruct')
col1, col2 = st.columns([1,1])

with col1:
    uploaded = st.file_uploader('Upload an image (will be resized to 224×224)', type=['png','jpg','jpeg'])
    mask_ratio = st.slider('Mask ratio (fraction of patches masked)', min_value=0.0, max_value=0.95, value=0.75, step=0.05)
    use_model = st.checkbox('Attempt to use checkpoint model (if compatible)', value=False)
    reconstruct_btn = st.button('Reconstruct')
    st.markdown('---')
    st.markdown('Checkpoint will be downloaded automatically if missing.')

with col2:
    st.markdown('## Outputs')
    out_cols = st.columns(3)
    orig_slot = out_cols[0]
    masked_slot = out_cols[1]
    recon_slot = out_cols[2]
    orig_slot.write('Original')
    masked_slot.write('Masked Input')
    recon_slot.write('Reconstruction')

if reconstruct_btn:
    if uploaded is None:
        st.error('Please upload an image first.')
    else:
        img = Image.open(uploaded).convert('RGB')
        tensor = to_tensor(img)
        patches = patchify(tensor)  # (N, C, p, p)
        num = patches.shape[0]
        mask = mask_patches(num, mask_ratio)
        # convert boolean mask (numpy) to torch boolean tensor for indexing
        mask = torch.from_numpy(mask).to(torch.bool)
        masked_patches = patches.clone()
        # For masked display, fill masked patches with gray
        masked_display = patches.clone()
        masked_display[mask] = 0.5

        # Reconstruction: try model (not implemented auto-load), else fallback
        if use_model and model_loaded and model is not None:
            # Placeholder: if user provides compatible model, plug it in here
            with st.spinner('Running model inference...'):
                model.eval()
                with torch.no_grad():
                    # Users must adapt this branch to their model signature
                    rec_patches = model.infer(patches, mask)
        else:
            rec_patches = simple_reconstruct(patches, mask)

        # Convert tensors to images for display
        orig_img = (tensor * 255).permute(1,2,0).numpy().astype(np.uint8)
        masked_img = unpatchify(masked_display).permute(1,2,0).numpy()
        masked_img = (masked_img * 255).astype(np.uint8)
        recon_img = unpatchify(rec_patches).permute(1,2,0).numpy()
        recon_img = np.clip(recon_img * 255, 0, 255).astype(np.uint8)

        orig_slot.image(orig_img, use_container_width=True)
        masked_slot.image(masked_img, use_container_width=True)
        recon_slot.image(recon_img, use_container_width=True)

    # checkpoint auto-download handled at startup; model (if present) was attempted to be loaded

# Show preview of uploaded image immediately so user knows upload succeeded
if uploaded is not None:
    try:
        preview_img = Image.open(uploaded).convert('RGB')
        preview_tensor = to_tensor(preview_img)
        preview_arr = (preview_tensor * 255).permute(1,2,0).numpy().astype(np.uint8)
        orig_slot.image(preview_arr, use_container_width=True)
    except Exception:
        pass

        # Metrics on whole image (since masked patches were reconstructed)
        try:
            psnr = compare_psnr(orig_img, recon_img, data_range=255)
            ssim = None
            if compare_ssim is not None:
                try:
                    ssim = compare_ssim(orig_img, recon_img, multichannel=True, data_range=255)
                except TypeError:
                    ssim = compare_ssim(orig_img, recon_img, channel_axis=2, data_range=255)

            if ssim is None:
                st.markdown(f'**PSNR:** {psnr:.2f} dB  \n**SSIM:** N/A (scikit-image not installed)')
            else:
                st.markdown(f'**PSNR:** {psnr:.2f} dB  \n**SSIM:** {ssim:.4f}')
        except Exception as e:
            st.warning(f'Could not compute PSNR/SSIM: {e}')

st.sidebar.markdown('---')
st.sidebar.write('Files in repo:')
for f in ['README.md','app.py','requirements.txt','pth/model_epoch_30.pth','assignment-2-generative-ai-22f-3875-1 (3).ipynb']:
    if os.path.exists(f):
        st.sidebar.write(f)
    else:
        st.sidebar.write(f'{f} (missing)')

st.sidebar.markdown('---')
st.sidebar.markdown('Notes:\n- If you want model inference, add your model class to this file and load the `pth` checkpoint into it.\n- The app uses a robust fallback so the UI works even without a matching checkpoint.')
