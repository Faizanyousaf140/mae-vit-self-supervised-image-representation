"""Original MAE architecture extracted from the owner's training notebook.
Only model definitions are included; no training data, notebook outputs or credentials.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Config:
    IMAGE_SIZE = 224
    PATCH_SIZE = 16
    NUM_PATCHES = 196
    ENC_DIM = 768
    ENC_DEPTH = 12
    ENC_HEADS = 12
    ENC_MLP_RATIO = 4
    DEC_DIM = 384
    DEC_DEPTH = 12
    DEC_HEADS = 6
    DEC_MLP_RATIO = 4


class PatchEmbed(nn.Module):
    """Split image into non-overlapping patches and embed them."""
    
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        # x: (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.proj(x)                    # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)                    # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)              # (B, num_patches, embed_dim)
        return x

class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self Attention from scratch."""
    
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)            # each: (B, heads, N, head_dim)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class MLP(nn.Module):
    """Feed-Forward Network (MLP block in Transformer)."""
    
    def __init__(self, dim, mlp_ratio=4, dropout=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class TransformerBlock(nn.Module):
    """Standard Transformer Encoder Block."""
    
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, dropout)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """2D sinusoidal positional embedding."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # (2, grid_size, grid_size)
    grid = np.stack(grid, axis=0).reshape(2, -1)  # (2, N)
    
    assert embed_dim % 2 == 0
    emb_h = _get_1d_sincos_pos_embed(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)  # (N, embed_dim)
    return torch.tensor(emb, dtype=torch.float32)

def _get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.outer(pos, omega)  # (N, embed_dim/2)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)  # (N, embed_dim)
    return emb

class MAEEncoder(nn.Module):
    """
    MAE Encoder: ViT-Base/16
    - Patch size: 16x16
    - Embed dim: 768
    - Depth: 12
    - Heads: 12
    - Only sees 25% visible patches (NO mask tokens)
    """
    
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        dropout=0.0
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embedding (fixed sincos, not learnable)
        pos_embed = get_2d_sincos_pos_embed(embed_dim, img_size // patch_size)
        # Add 1 for CLS token
        cls_pos = torch.zeros(1, embed_dim)
        pos_embed = torch.cat([cls_pos, pos_embed], dim=0)  # (1+N, D)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))  # (1, 1+N, D)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def random_masking(self, x, mask_ratio=0.75):
        """
        Perform random masking. Keep (1 - mask_ratio) fraction visible.
        Returns:
            x_visible: (B, num_visible, D) - only visible patches
            mask: (B, N) - binary mask, 1=masked, 0=visible
            ids_restore: (B, N) - indices to restore original order
        """
        B, N, D = x.shape
        num_keep = int(N * (1 - mask_ratio))
        
        # Random noise for shuffling
        noise = torch.rand(B, N, device=x.device)
        
        # Sort: small values first = visible
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        
        # Keep first num_keep tokens
        ids_keep = ids_shuffle[:, :num_keep]
        x_visible = torch.gather(
            x, dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )
        
        # Binary mask: 0=visible, 1=masked
        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_visible, mask, ids_restore
    
    def forward(self, x, mask_ratio=0.75):
        # Patch embed
        x = self.patch_embed(x)                         # (B, N, D)
        
        # Add positional embedding (skip CLS position)
        x = x + self.pos_embed[:, 1:, :]               # (B, N, D)
        
        # Random masking: keep only visible
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        
        # Prepend CLS token
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        cls = cls + self.pos_embed[:, :1, :]
        x = torch.cat([cls, x], dim=1)                 # (B, 1+num_visible, D)
        
        # Transformer
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        
        return x, mask, ids_restore

class MAEDecoder(nn.Module):
    """
    MAE Decoder: ViT-Small/16
    - Embed dim: 384
    - Depth: 12
    - Heads: 6
    - Reconstructs full image from visible + mask tokens
    """
    
    def __init__(
        self,
        num_patches=196,
        patch_size=16,
        encoder_dim=768,
        decoder_dim=384,
        decoder_depth=12,
        decoder_heads=6,
        mlp_ratio=4,
        dropout=0.0
    ):
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_dim = decoder_dim
        
        # Project encoder output to decoder dimension
        self.encoder_to_decoder = nn.Linear(encoder_dim, decoder_dim)
        
        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        
        # Decoder positional embedding (fixed sincos)
        grid_size = int(num_patches ** 0.5)
        pos_embed = get_2d_sincos_pos_embed(decoder_dim, grid_size)
        cls_pos = torch.zeros(1, decoder_dim)
        pos_embed = torch.cat([cls_pos, pos_embed], dim=0)  # (1+N, D)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_dim, decoder_heads, mlp_ratio, dropout)
            for _ in range(decoder_depth)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        
        # Prediction head: map each patch token to pixel values
        pixel_per_patch = patch_size * patch_size * 3
        self.pred_head = nn.Linear(decoder_dim, pixel_per_patch)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, encoder_output, ids_restore):
        """
        Args:
            encoder_output: (B, 1+num_visible, encoder_dim) - includes CLS token
            ids_restore: (B, N) - indices to restore original order
        Returns:
            pred: (B, N, patch_size^2 * 3) - pixel predictions for all patches
        """
        B = encoder_output.shape[0]
        N = self.num_patches
        
        # Project encoder tokens to decoder dim
        x = self.encoder_to_decoder(encoder_output)  # (B, 1+num_visible, D_dec)
        
        # Separate CLS from patch tokens
        cls_token = x[:, :1, :]       # (B, 1, D_dec)
        patch_tokens = x[:, 1:, :]   # (B, num_visible, D_dec)
        
        num_visible = patch_tokens.shape[1]
        num_masked = N - num_visible
        
        # Expand mask tokens for all masked positions
        mask_tokens = self.mask_token.expand(B, num_masked, -1)  # (B, num_masked, D_dec)
        
        # Concatenate visible + mask tokens
        full_tokens = torch.cat([patch_tokens, mask_tokens], dim=1)  # (B, N, D_dec)
        
        # Restore original patch order using ids_restore
        full_tokens = torch.gather(
            full_tokens, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim)
        )  # (B, N, D_dec)
        
        # Add decoder positional embeddings
        full_tokens = full_tokens + self.pos_embed[:, 1:, :]  # skip CLS pos
        
        # Prepend CLS token with positional embedding
        cls_token = cls_token + self.pos_embed[:, :1, :]
        full_tokens = torch.cat([cls_token, full_tokens], dim=1)  # (B, 1+N, D_dec)
        
        # Transformer
        for blk in self.blocks:
            full_tokens = blk(full_tokens)
        full_tokens = self.norm(full_tokens)
        
        # Prediction: drop CLS, apply head
        patch_out = full_tokens[:, 1:, :]  # (B, N, D_dec)
        pred = self.pred_head(patch_out)   # (B, N, patch_size^2 * 3)
        
        return pred

class MaskedAutoencoder(nn.Module):
    """Complete MAE: Encoder + Decoder with patchification utilities."""
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        self.encoder = MAEEncoder(
            img_size=cfg.IMAGE_SIZE,
            patch_size=cfg.PATCH_SIZE,
            embed_dim=cfg.ENC_DIM,
            depth=cfg.ENC_DEPTH,
            num_heads=cfg.ENC_HEADS,
            mlp_ratio=cfg.ENC_MLP_RATIO
        )
        
        self.decoder = MAEDecoder(
            num_patches=cfg.NUM_PATCHES,
            patch_size=cfg.PATCH_SIZE,
            encoder_dim=cfg.ENC_DIM,
            decoder_dim=cfg.DEC_DIM,
            decoder_depth=cfg.DEC_DEPTH,
            decoder_heads=cfg.DEC_HEADS,
            mlp_ratio=cfg.DEC_MLP_RATIO
        )
    
    def patchify(self, imgs):
        """
        Convert image tensor to patches.
        imgs: (B, 3, H, W)
        return: (B, N, patch_size^2 * 3)
        """
        p = self.cfg.PATCH_SIZE
        assert imgs.shape[2] == imgs.shape[3]  # square
        h = w = imgs.shape[2] // p
        
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(imgs.shape[0], h * w, p * p * 3)
        return x
    
    def unpatchify(self, patches):
        """
        Convert patches back to image.
        patches: (B, N, patch_size^2 * 3)
        return: (B, 3, H, W)
        """
        p = self.cfg.PATCH_SIZE
        h = w = int(patches.shape[1] ** 0.5)
        
        x = patches.reshape(patches.shape[0], h, w, p, p, 3)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(patches.shape[0], 3, h * p, w * p)
        return x
    
    def compute_loss(self, imgs, pred, mask):
        """
        MSE loss only on masked patches.
        imgs:  (B, 3, H, W)
        pred:  (B, N, patch_size^2 * 3)
        mask:  (B, N) - 1=masked, 0=visible
        """
        target = self.patchify(imgs)       # (B, N, p^2*3)
        
        # Normalize target per-patch (as in original MAE paper)
        mean = target.mean(dim=-1, keepdim=True)
        var  = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()
        
        loss = (pred - target) ** 2        # (B, N, p^2*3)
        loss = loss.mean(dim=-1)           # (B, N)
        
        # Only masked patches
        loss = (loss * mask).sum() / mask.sum()
        return loss
    
    def forward(self, imgs, mask_ratio=0.75):
        # Encode visible patches
        enc_out, mask, ids_restore = self.encoder(imgs, mask_ratio)
        
        # Decode: reconstruct all patches
        pred = self.decoder(enc_out, ids_restore)
        
        # Compute loss on masked patches
        loss = self.compute_loss(imgs, pred, mask)
        
        return loss, pred, mask
