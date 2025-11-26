import os
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional, Any, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

# --- Conditional Imports ---
try:
    from model import ViTForClassfication
    from utils import load_experiment
except ImportError:
    print("WARNING: 'model.py' or 'utils.py' not found. Ensure they are in the same directory.")
    ViTForClassfication = None
    load_experiment = None


# ==========================================
# 1. CONFIGURATION
# ==========================================

@dataclass
class Config:
    CLASSES: Tuple[str, ...] = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    OUTPUT_DIR: str = "vit_2_analysis"
    EXP_NAME: str = "vit-cifar10-with-100-epochs-batch-128v4"
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE: int = 32
    PATCH_SIZE: int = 4
    GRID_PADDING: int = 4  # For Zoom inversion logic


# ==========================================
# 2. UTILITIES
# ==========================================

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert (C, H, W) tensor to numpy (H, W, C) range [0,1]."""
    img = tensor.cpu().detach().numpy().transpose(1, 2, 0)
    return np.clip(img * 0.5 + 0.5, 0, 1)


def save_original(tensor: torch.Tensor, path: str) -> None:
    plt.imsave(path, denormalize(tensor))


def resize_to_model(tensor: torch.Tensor, size: Tuple[int, int] = (32, 32)) -> torch.Tensor:
    """Helper to interpolate tensor to model input size."""
    if len(tensor.shape) == 3:
        tensor = tensor.unsqueeze(0)
    return F.interpolate(tensor, size=size, mode='bilinear')[0]


# ==========================================
# 3. MODEL INTERFACE
# ==========================================

class ModelWrapper:
    @staticmethod
    def get_head_importance(model: nn.Module) -> Optional[List[torch.Tensor]]:
        """
        Calculates the importance of each head based on the norm of its output projection weights.
        Returns a list of tensors (one per layer), where each tensor contains normalized weights for the heads.
        """
        importances = []
        try:
            n_heads = model.config["num_attention_heads"]
            # Iterate over layers to access attention weights
            for block in model.encoder.blocks:
                # Weight shape: (hidden_size, all_head_size)
                # Note: nn.Linear weights are (out_features, in_features)
                w = block.attention.output_projection.weight

                # Reshape to isolate heads in the input dimension (dim 1)
                # We view as (hidden, n_heads, head_dim)
                # This assumes the all_head_size dimension is concatenated [h1, h2, ...] which is standard
                w_reshaped = w.view(w.shape[0], n_heads, -1)

                # Calculate Frobenius norm for each head's projection matrix
                # Norm over output dim (0) and head_dim (2)
                norms = torch.norm(w_reshaped, dim=(0, 2))

                # Normalize so they sum to 1 (to maintain probability mass in rollout)
                norms = norms / (norms.sum() + 1e-6)
                importances.append(norms)
            return importances
        except Exception as e:
            print(f"Warning: Could not calculate head importance (Weighted Attention disabled): {e}")
            return None

    @staticmethod
    def get_output(model: nn.Module, img_tensor: torch.Tensor, device: str, topk: int = 4, use_weighted: bool = True) -> \
    Tuple[torch.Tensor, np.ndarray, List[Tuple[str, float]]]:
        """
        Runs inference and computes Attention Rollout.
        Args:
            use_weighted: If True, weights attention heads by their output projection norm (W_O).
        """
        model.eval()
        with torch.no_grad():
            input_tensor = img_tensor.unsqueeze(0).to(device)
            logits, attns = model(input_tensor, output_attentions=True)

            # Probabilities
            probs = F.softmax(logits, dim=1)
            top_p, top_i = torch.topk(probs, topk)
            preds = [(Config.CLASSES[idx], prob.item()) for idx, prob in zip(top_i[0], top_p[0])]

        # Stack layers: (Layers, Heads, Seq, Seq)
        raw_attns = torch.stack([a[0] for a in attns]).cpu()

        # Get Head Importances for Weighted Rollout
        layer_weights = None
        if use_weighted:
            layer_weights = ModelWrapper.get_head_importance(model)

        # Compute Mean/Weighted Rollout
        # Start with Identity matrix
        rollout = torch.eye(attns[0].size(-1)).to(device)

        for i, layer_attn in enumerate(attns):
            heads = layer_attn[0]  # (Heads, Seq, Seq)

            if layer_weights is not None:
                # Weighted Average over heads
                # weights: (Heads) -> (Heads, 1, 1)
                w_h = layer_weights[i].to(device).view(-1, 1, 1)
                w = (heads * w_h).sum(dim=0)
            else:
                # Simple Average
                w = heads.mean(dim=0)

                # Add residual connection (Identity)
            w = w + torch.eye(heads.size(1)).to(device)
            # Normalize
            w = w / w.sum(dim=-1, keepdim=True)
            # Multiply
            rollout = torch.matmul(w, rollout)

        # Extract CLS token attention to other tokens (index 0 to 1:)
        mask = rollout[0, 1:]

        # Reshape to grid
        w_dim = int(mask.size(0) ** 0.5)
        mask = mask.reshape(w_dim, w_dim)

        # Upscale to original image size
        img_h, img_w = img_tensor.shape[1], img_tensor.shape[2]
        mask_up = F.interpolate(mask.unsqueeze(0).unsqueeze(0), size=(img_h, img_w), mode='bilinear')[0, 0]

        return raw_attns, mask_up.detach().cpu().numpy(), preds


# ==========================================
# 4. PLOTTING
# ==========================================

class Plotter:
    @staticmethod
    def _interpolate_map(map_tensor: torch.Tensor, size: Tuple[int, int]) -> np.ndarray:
        """Helper to resize 8x8 attention maps to image size."""
        m = map_tensor.unsqueeze(0).unsqueeze(0)
        m = F.interpolate(m, size=size, mode='bilinear')[0, 0]
        return m.cpu().numpy()

    @staticmethod
    def plot_atlas(atlas_data: List[Tuple], n_heads: int, save_path: str, title_suffix: str = "",
                   true_label: str = "") -> None:
        n_rows = len(atlas_data)
        fig, axes = plt.subplots(n_rows, n_heads + 1, figsize=(n_heads * 2.2 + 2, n_rows * 2.2))
        fig.suptitle(f"Head Atlas: {title_suffix} (True: {true_label})", y=1.0)

        for i, (name, img_t, heads, preds) in enumerate(atlas_data):
            img = denormalize(img_t)

            top_pred, top_prob = preds[0]
            if top_pred == true_label:
                text_str = f"{name}\nTrue\n({top_prob:.1%})"
                text_color = 'green'
            else:
                text_str = f"{name}\nPred: {top_pred} ({top_prob:.0%})\n"
                text_color = 'red'

            # Original Image column
            if n_rows > 1:
                ax_img = axes[i, 0]
            else:
                ax_img = axes[0] if n_heads == 0 else axes[0]

            axes[i, 0].imshow(img)
            axes[i, 0].text(-2, 16, text_str, fontsize=9, ha='right', va='center', color=text_color, weight='bold')
            axes[i, 0].axis('off')

            # Heads columns
            for h in range(n_heads):
                ax = axes[i, h + 1]
                ax.imshow(img)
                ax.imshow(heads[h], cmap='jet', alpha=0.6)
                ax.axis('off')
                if i == 0: ax.set_title(f"H{h}", fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_attention_grid_with_marginals(
            data_tensor: torch.Tensor,
            img_tensor: torch.Tensor,
            save_path: str,
            title: str,
            preds: Optional[List[Tuple[str, float]]] = None,
            labels: Optional[List[str]] = None
    ) -> None:
        nl, nh = data_tensor.shape[0], data_tensor.shape[1]
        img_np = denormalize(img_tensor)
        h_img, w_img = img_tensor.shape[1], img_tensor.shape[2]

        # 1. Prepare Data
        if len(data_tensor.shape) == 4 and data_tensor.shape[-1] == data_tensor.shape[-2]:
            attn_maps = data_tensor[..., 0, 1:].reshape(nl, nh, 8, 8)
        else:
            attn_maps = data_tensor

        # Calculate Marginals
        avg_head = attn_maps.mean(dim=0)  # (H, 8, 8)
        avg_layer = attn_maps.mean(dim=1)  # (L, 8, 8)
        avg_global = attn_maps.mean(dim=(0, 1))  # (8, 8)

        # 2. Setup Plot
        fig, axes = plt.subplots(nl + 1, nh + 2, figsize=((nh + 2) * 2, (nl + 1) * 2))

        subtitle = ""
        if labels and len(labels) == 4:
            subtitle += f"\nTL:{labels[0]} | TR:{labels[1]}\nBL:{labels[2]} | BR:{labels[3]}"

        if preds:
            subtitle += "\nTop-4: " + " | ".join([f"{p[0]}:{p[1]:.2f}" for p in preds])
        fig.suptitle(f"{title}{subtitle}", y=1.02, fontsize=12)

        # 3. Plot Main Grid
        for l in range(nl):
            axes[l, 0].imshow(img_np)
            axes[l, 0].set_ylabel(f"L{l}", fontsize=12, weight='bold')
            axes[l, 0].set_xticks([])
            axes[l, 0].set_yticks([])

            for h in range(nh):
                mask = Plotter._interpolate_map(attn_maps[l, h], (h_img, w_img))
                axes[l, h + 1].imshow(img_np)
                axes[l, h + 1].imshow(mask, cmap='jet', alpha=0.6)
                axes[l, h + 1].axis('off')

            mask_l = Plotter._interpolate_map(avg_layer[l], (h_img, w_img))
            axes[l, nh + 1].imshow(img_np)
            axes[l, nh + 1].imshow(mask_l, cmap='jet', alpha=0.6)
            axes[l, nh + 1].axis('off')
            axes[l, nh + 1].set_title(f"L{l} Avg" if l == 0 else "", fontsize=10, color='blue')

        # 4. Plot Bottom Row
        row_avg = nl
        axes[row_avg, 0].text(0.5, 0.5, "Avg\nper Head", ha='center', va='center', weight='bold')
        axes[row_avg, 0].axis('off')

        for h in range(nh):
            mask_h = Plotter._interpolate_map(avg_head[h], (h_img, w_img))
            axes[row_avg, h + 1].imshow(img_np)
            axes[row_avg, h + 1].imshow(mask_h, cmap='jet', alpha=0.6)
            axes[row_avg, h + 1].axis('off')
            axes[row_avg, h + 1].set_title(f"H{h} Avg", fontsize=10, color='blue')

        mask_g = Plotter._interpolate_map(avg_global, (h_img, w_img))
        axes[row_avg, nh + 1].imshow(img_np)
        axes[row_avg, nh + 1].imshow(mask_g, cmap='jet', alpha=0.6)
        axes[row_avg, nh + 1].axis('off')
        axes[row_avg, nh + 1].set_title("Global Avg", fontsize=10, color='purple', weight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_stability_merged(summary: Dict, nl: int, nh: int, title: str, save_path: str) -> None:
        intersect = summary['intersect']  # (L, H, 32, 32)
        diff = summary['diff']  # (L, H, 32, 32)

        stab_avg_head = intersect.mean(axis=0)
        stab_avg_layer = intersect.mean(axis=1)
        stab_global = intersect.mean(axis=(0, 1))

        vol_avg_head = diff.mean(axis=0)
        vol_avg_layer = diff.mean(axis=1)
        vol_global = diff.mean(axis=(0, 1))

        cols = 1 + nh + 1 + 1 + nh + 1
        rows = nl + 1

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
        fig.suptitle(title, y=1.02, fontsize=14)

        idx_label = 0
        idx_stab_start = 1
        idx_stab_avg = 1 + nh
        idx_spacer = 1 + nh + 1
        idx_vol_start = idx_spacer + 1
        idx_vol_avg = idx_vol_start + nh

        # --- Fill Grid ---
        for l in range(nl):
            axes[l, idx_label].text(0.5, 0.5, f"L{l}", ha='center', weight='bold')
            axes[l, idx_label].axis('off')

            for h in range(nh):
                axes[l, idx_stab_start + h].imshow(intersect[l, h], cmap='inferno')
                axes[l, idx_stab_start + h].axis('off')
                if l == 0: axes[l, idx_stab_start + h].set_title(f"H{h}", fontsize=8)

            axes[l, idx_stab_avg].imshow(stab_avg_layer[l], cmap='inferno')
            axes[l, idx_stab_avg].axis('off')
            if l == 0: axes[l, idx_stab_avg].set_title("L-Avg", fontsize=8, color='blue')

            axes[l, idx_spacer].axis('off')

            for h in range(nh):
                axes[l, idx_vol_start + h].imshow(diff[l, h], cmap='Blues')
                axes[l, idx_vol_start + h].axis('off')
                if l == 0: axes[l, idx_vol_start + h].set_title(f"H{h}", fontsize=8)

            axes[l, idx_vol_avg].imshow(vol_avg_layer[l], cmap='Blues')
            axes[l, idx_vol_avg].axis('off')
            if l == 0: axes[l, idx_vol_avg].set_title("L-Avg", fontsize=8, color='blue')

        # --- Fill Bottom Row ---
        row_avg = nl
        axes[row_avg, idx_label].text(0.5, 0.5, "Avg", ha='center', weight='bold')
        axes[row_avg, idx_label].axis('off')

        for h in range(nh):
            axes[row_avg, idx_stab_start + h].imshow(stab_avg_head[h], cmap='inferno')
            axes[row_avg, idx_stab_start + h].axis('off')
            axes[row_avg, idx_stab_start + h].set_title("Avg", fontsize=8, color='blue')

        axes[row_avg, idx_stab_avg].imshow(stab_global, cmap='inferno')
        axes[row_avg, idx_stab_avg].axis('off')
        axes[row_avg, idx_stab_avg].set_title("Global", fontsize=8, color='purple', weight='bold')

        axes[row_avg, idx_spacer].axis('off')

        for h in range(nh):
            axes[row_avg, idx_vol_start + h].imshow(vol_avg_head[h], cmap='Blues')
            axes[row_avg, idx_vol_start + h].axis('off')
            axes[row_avg, idx_vol_start + h].set_title("Avg", fontsize=8, color='blue')

        axes[row_avg, idx_vol_avg].imshow(vol_global, cmap='Blues')
        axes[row_avg, idx_vol_avg].axis('off')
        axes[row_avg, idx_vol_avg].set_title("Global", fontsize=8, color='purple', weight='bold')

        axes[0, idx_stab_start + nh // 2].text(0.5, 1.3, "STABILITY (Intersect)",
                                               ha='center', transform=axes[0, idx_stab_start + nh // 2].transAxes,
                                               fontsize=12, weight='bold')
        axes[0, idx_vol_start + nh // 2].text(0.5, 1.3, "VOLATILITY (Difference)",
                                              ha='center', transform=axes[0, idx_vol_start + nh // 2].transAxes,
                                              fontsize=12, weight='bold')

        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()


# ==========================================
# 5. DATA COLLECTION
# ==========================================

class DataCollector:
    @staticmethod
    def collect_buckets(model: nn.Module, loader: Any, device: str, max_correct: int = 100) -> Dict[
        str, Dict[str, List[torch.Tensor]]]:
        buckets = {c: {'correct': [], 'incorrect': []} for c in Config.CLASSES}
        model.eval()
        print("Collecting Samples...")

        with torch.no_grad():
            for images, labels in tqdm(loader):
                images, labels = images.to(device), labels.to(device)
                logits, _ = model(images)
                preds = logits.argmax(dim=1)

                for i in range(len(labels)):
                    lbl = Config.CLASSES[labels[i].item()]
                    prd = Config.CLASSES[preds[i].item()]

                    if lbl == prd:
                        if len(buckets[lbl]['correct']) < max_correct:
                            buckets[lbl]['correct'].append(images[i].cpu())
                    else:
                        if len(buckets[lbl]['incorrect']) < 2:
                            buckets[lbl]['incorrect'].append(images[i].cpu())

                if sum(len(b['correct']) for b in buckets.values()) >= max_correct * len(Config.CLASSES):
                    break
        return buckets


# ==========================================
# 6. EXPERIMENT CLASSES
# ==========================================

class GridMaker:
    def __init__(self, buckets: Dict):
        self.buckets = buckets

    def make_grid(self, images: List[torch.Tensor]) -> torch.Tensor:
        """Stitches 4 images into a 2x2 grid (C, 2H, 2W) then resizes to (C, H, W)."""
        top = torch.cat([images[0], images[1]], dim=2)
        bot = torch.cat([images[2], images[3]], dim=2)
        grid = torch.cat([top, bot], dim=1)
        return resize_to_model(grid)

    def get_case_identical(self, img: torch.Tensor, label: str) -> Tuple[torch.Tensor, List[str], str]:
        """4 Identical copies."""
        return self.make_grid([img, img, img, img]), [label] * 4, "4 Identical Copies"

    def get_case_similar(self, img: torch.Tensor, label: str) -> Tuple[torch.Tensor, List[str], str]:
        """4 variations of SAME image."""
        v1 = img
        v2 = torch.flip(img, [2])
        v3 = resize_to_model(img[:, 4:28, 4:28])  # Zoom
        v4 = torch.clamp(img + torch.randn_like(img) * 0.15, -1, 1)  # Noise

        lbls = [f"{label}", f"{label}(Flip)", f"{label}(Zoom)", f"{label}(Noise)"]
        return self.make_grid([v1, v2, v3, v4]), lbls, "4 Augmentations"

    def get_case_occlusion(self, img_bg: torch.Tensor, img_fg: torch.Tensor, label_bg: str, label_fg: str) -> Tuple[
        torch.Tensor, List[str], str]:
        """
        Creates an occlusion test case.
        Pastes a resized (16x16) FG image into the center of the BG image.
        Output is a grid of 4 identical occluded images to test consistency.
        """
        # Resize FG to 16x16 (half size)
        fg_small = F.interpolate(img_fg.unsqueeze(0), size=(16, 16), mode='bilinear')[0]

        # Create Occluded Image
        combined = img_bg.clone()
        # Center coords: (32-16)/2 = 8
        combined[:, 8:24, 8:24] = fg_small

        # Replicate 4 times
        grid = self.make_grid([combined] * 4)
        lbls = [f"Bg:{label_bg}\nFg:{label_fg}"] * 4
        return grid, lbls, "Occlusion Test"

    def get_case_mixup(self, img1: torch.Tensor, img2: torch.Tensor, label1: str, label2: str, alpha: float = 0.6) -> \
    Tuple[torch.Tensor, List[str], str]:
        """
        Creates an Alpha Blending (Mixup) test case.
        mix = alpha * img1 + (1-alpha) * img2
        """
        mix = alpha * img1 + (1.0 - alpha) * img2

        # Replicate 4 times
        grid = self.make_grid([mix] * 4)
        lbls = [f"Mix\n{alpha:.1f}{label1}\n{1 - alpha:.1f}{label2}"] * 4
        return grid, lbls, "Alpha Blending (Mixup)"

    def get_case_mixed(self, case_type: int, primary_class: str = None) -> Tuple[
        Optional[torch.Tensor], Optional[List[str]], Optional[str]]:
        c_list = list(Config.CLASSES)
        if primary_class:
            c_list.remove(primary_class)
            random.shuffle(c_list)
            c_list = [primary_class] + c_list
        else:
            random.shuffle(c_list)

        imgs, lbls = [], []
        try:
            if case_type == 1:  # ABCD
                for c in c_list[:4]:
                    if not self.buckets[c]['correct']: return None, None, None
                    imgs.append(random.choice(self.buckets[c]['correct']))
                    lbls.append(c)
                title = "Mixed (ABCD)"
            elif case_type == 2:  # AABC
                cA, cB, cC = c_list[:3]
                if len(self.buckets[cA]['correct']) < 2: return None, None, None
                imgs.extend(random.sample(self.buckets[cA]['correct'], 2))
                imgs.append(random.choice(self.buckets[cB]['correct']))
                imgs.append(random.choice(self.buckets[cC]['correct']))
                lbls = [cA, cA, cB, cC]
                title = "Mixed (AABC)"
            elif case_type == 3:  # AAAB
                cA, cB = c_list[:2]
                if len(self.buckets[cA]['correct']) < 3: return None, None, None
                imgs.extend(random.sample(self.buckets[cA]['correct'], 3))
                imgs.append(random.choice(self.buckets[cB]['correct']))
                lbls = [cA, cA, cA, cB]
                title = f"Quasi-Similar ({cA})"
            elif case_type == 4:  # AABB
                cA, cB = c_list[:2]
                if len(self.buckets[cA]['correct']) < 2: return None, None, None
                if len(self.buckets[cB]['correct']) < 2: return None, None, None
                imgs.extend(random.sample(self.buckets[cA]['correct'], 2))
                imgs.extend(random.sample(self.buckets[cB]['correct'], 2))
                lbls = [cA, cA, cB, cB]
                title = "Mixed (AABB)"
            else:
                return None, None, None
        except (IndexError, ValueError):
            return None, None, None
        return self.make_grid(imgs), lbls, title


class GeometricConsistency:
    def __init__(self, base_img: torch.Tensor, true_label: str):
        self.base_img = base_img
        self.true_label = true_label
        self.variations: List[Tuple[str, torch.Tensor, Callable]] = []
        self._generate_variations()

    def _generate_variations(self):
        self.variations.append(("Original", self.base_img, lambda m: m))
        self.variations.append(("Flip", torch.flip(self.base_img, [2]), lambda m: torch.flip(m, [1])))

        zoom = resize_to_model(self.base_img[:, 4:28, 4:28])

        def inv_zoom(m):
            s = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(24, 24), mode='bilinear')[0, 0]
            return F.pad(s, (4, 4, 4, 4), "constant", 0)

        self.variations.append(("Zoom", zoom, inv_zoom))

        trans = torch.roll(self.base_img, shifts=4, dims=2)

        def inv_trans(m): return torch.roll(m, shifts=-4, dims=1)

        self.variations.append(("Trans", trans, inv_trans))

        rot90 = TF.rotate(self.base_img, 90)
        self.variations.append(("Rot90", rot90, lambda m: TF.rotate(m.unsqueeze(0), -90).squeeze(0)))

        rot180 = TF.rotate(self.base_img, 180)
        self.variations.append(("Rot180", rot180, lambda m: TF.rotate(m.unsqueeze(0), -180).squeeze(0)))

        shear = TF.affine(self.base_img, angle=0, translate=[0, 0], scale=1.0, shear=[20, 0])

        def inv_shear(m): return TF.affine(m.unsqueeze(0), angle=0, translate=[0, 0], scale=1.0,
                                           shear=[-20, 0]).squeeze(0)

        self.variations.append(("Shear", shear, inv_shear))

        bright = TF.adjust_brightness(self.base_img, 1.5)
        self.variations.append(("Bright", bright, lambda m: m))

        contrast = TF.adjust_contrast(self.base_img, 2.0)
        self.variations.append(("Contrast", contrast, lambda m: m))

        blur = TF.gaussian_blur(self.base_img, 3)
        self.variations.append(("Blur", blur, lambda m: m))

    def get_groups(self) -> Dict[str, List[int]]:
        return {
            "Geometric": [0, 1, 2, 3],
            "Rotation": [0, 4, 5, 6],
            "Photometric": [0, 7, 8, 9],
            "Overall": list(range(10))
        }

    def run_group(self, model: nn.Module, device: str, group_indices: List[int]) -> Tuple[Dict, List, int, int]:
        dummy_raw, _, _ = ModelWrapper.get_output(model, self.base_img, device)
        n_layers, n_heads = dummy_raw.shape[0], dummy_raw.shape[1]

        aligned_heads = []
        atlas_data = []
        raw_attns_list = []

        for idx in group_indices:
            name, img, inv_fn = self.variations[idx]
            raw, _, preds = ModelWrapper.get_output(model, img, device, topk=3)
            raw_attns_list.append(raw)

            last_heads = raw[-1, :, 0, 1:].reshape(n_heads, 8, 8)
            last_up = F.interpolate(last_heads.unsqueeze(1), size=(32, 32), mode='bilinear').squeeze(1)
            atlas_data.append((name, img, last_up.cpu().numpy(), preds))

            cls_attn = raw[:, :, 0, 1:].reshape(n_layers * n_heads, 8, 8)
            cls_up = F.interpolate(cls_attn.unsqueeze(1), size=(32, 32), mode='bilinear').squeeze(1)

            cls_aligned = torch.stack([inv_fn(m) for m in cls_up])
            aligned_heads.append(cls_aligned.reshape(n_layers, n_heads, 32, 32))

        stack = torch.stack(aligned_heads)
        intersect = torch.min(stack, dim=0)[0]
        total_sum = torch.sum(stack, dim=0)
        n_vars = stack.shape[0]
        diff = total_sum - (intersect * n_vars)
        diff = torch.clamp(diff, min=0)

        stack_raw = torch.stack(raw_attns_list)
        avg_attn = stack_raw.mean(dim=0)

        summary = {
            'intersect': intersect.numpy(),
            'diff': diff.numpy(),
            'avg_attn': avg_attn
        }
        return summary, atlas_data, n_layers, n_heads


# ==========================================
# 7. MAIN LOGIC
# ==========================================

def run_consistency_analysis(model: nn.Module, buckets: Dict, output_dir: str):
    print("Running Consistency Analysis...")
    for cls in Config.CLASSES:
        if not buckets[cls]['correct']: continue
        img = buckets[cls]['correct'][0].to(Config.DEVICE)

        cls_dir = os.path.join(output_dir, "consistency", cls)
        os.makedirs(cls_dir, exist_ok=True)
        save_original(img, os.path.join(cls_dir, "original.png"))

        consist = GeometricConsistency(img, true_label=cls)
        groups = consist.get_groups()

        for g_name, g_idxs in groups.items():
            summary, atlas_data, nl, nh = consist.run_group(model, Config.DEVICE, g_idxs)

            # 1. Atlas
            Plotter.plot_atlas(atlas_data, nh, os.path.join(cls_dir, f"{g_name}_atlas.png"), g_name, true_label=cls)

            # 2. Average Attention (Combined)
            Plotter.plot_attention_grid_with_marginals(
                summary['avg_attn'], img,
                os.path.join(cls_dir, f"{g_name}_avg_attn_combined.png"),
                f"{cls} {g_name} Avg Attention"
            )

            # 3. Stability Grid (Combined with Marginals)
            Plotter.plot_stability_merged(
                summary, nl, nh, f"{cls} {g_name} Stability Analysis",
                os.path.join(cls_dir, f"{g_name}_stability_merged.png")
            )


def run_grid_analysis(model: nn.Module, buckets: Dict, output_dir: str):
    print("Running Grid Experiments...")
    grid_dir = os.path.join(output_dir, "grids")
    os.makedirs(grid_dir, exist_ok=True)
    gm = GridMaker(buckets)

    # Run grids for EVERY class
    for cls in Config.CLASSES:
        if len(buckets[cls]['correct']) < 3: continue
        cls_dir = os.path.join(grid_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)

        # A. Identical
        img = buckets[cls]['correct'][0].to(Config.DEVICE)
        g_img, lbls, title = gm.get_case_identical(img, cls)
        save_original(g_img, os.path.join(cls_dir, f"identical_{cls}_orig.png"))

        raw, _, preds = ModelWrapper.get_output(model, g_img, Config.DEVICE, topk=4)
        Plotter.plot_attention_grid_with_marginals(
            raw, g_img, os.path.join(cls_dir, f"identical_{cls}.png"), title, preds, labels=lbls
        )

        # B. Similar (3 Examples)
        for i in range(3):
            img = buckets[cls]['correct'][i].to(Config.DEVICE)
            g_img, lbls, title = gm.get_case_similar(img, cls)

            raw, _, preds = ModelWrapper.get_output(model, g_img, Config.DEVICE, topk=4)
            Plotter.plot_attention_grid_with_marginals(
                raw, g_img, os.path.join(cls_dir, f"similar_{cls}_{i}.png"), title, preds, labels=lbls
            )

        # C. Mixed (Quasi-Similar)
        g_img, lbls, title = gm.get_case_mixed(3, primary_class=cls)
        if g_img is not None:
            raw, _, preds = ModelWrapper.get_output(model, g_img.to(Config.DEVICE), Config.DEVICE, topk=4)
            Plotter.plot_attention_grid_with_marginals(
                raw, g_img, os.path.join(cls_dir, f"quasi_{cls}.png"), title, preds, labels=lbls
            )

    # D. Mixed (Global Cases - 3 examples each)
    mixed_dir = os.path.join(grid_dir, "mixed")
    os.makedirs(mixed_dir, exist_ok=True)

    cases = [(1, "ABCD"), (2, "AABC"), (4, "AABB")]
    for case_id, case_name in cases:
        for i in range(3):
            g_img, lbls, title = gm.get_case_mixed(case_id)
            if g_img is not None:
                g_img = g_img.to(Config.DEVICE)
                save_original(g_img, os.path.join(mixed_dir, f"mix_{case_name}_{i}_orig.png"))

                raw, _, preds = ModelWrapper.get_output(model, g_img, Config.DEVICE, topk=4)
                Plotter.plot_attention_grid_with_marginals(
                    raw, g_img, os.path.join(mixed_dir, f"mix_{case_name}_{i}_map.png"), f"{title} #{i}", preds,
                    labels=lbls
                )

    # E. Creative Experiments (Occlusion & Mixup) - using Weighted Attention
    creative_dir = os.path.join(grid_dir, "creative")
    os.makedirs(creative_dir, exist_ok=True)
    print("Running Creative Experiments (Weighted Attention)...")

    # Cycle through all classes: Class i vs Class i+1
    for i in range(len(Config.CLASSES)):
        cls_a = Config.CLASSES[i]
        cls_b = Config.CLASSES[(i + 1) % len(Config.CLASSES)]

        if len(buckets[cls_a]['correct']) > 0 and len(buckets[cls_b]['correct']) > 0:
            img_a = buckets[cls_a]['correct'][0].to(Config.DEVICE)
            img_b = buckets[cls_b]['correct'][0].to(Config.DEVICE)

            # 1. Occlusion
            g_img, lbls, title = gm.get_case_occlusion(img_a, img_b, cls_a, cls_b)
            # save_original(g_img, os.path.join(creative_dir, f"occlusion_{cls_a}_{cls_b}_orig.png"))

            # Run with Weighted Attention
            raw, _, preds = ModelWrapper.get_output(model, g_img, Config.DEVICE, topk=4, use_weighted=True)
            Plotter.plot_attention_grid_with_marginals(
                raw, g_img, os.path.join(creative_dir, f"occlusion_{cls_a}_{cls_b}.png"),
                f"{title} (Weighted)", preds, labels=lbls
            )

            # 2. Mixup
            g_img, lbls, title = gm.get_case_mixup(img_a, img_b, cls_a, cls_b, alpha=0.6)
            # save_original(g_img, os.path.join(creative_dir, f"mixup_{cls_a}_{cls_b}_orig.png"))

            raw, _, preds = ModelWrapper.get_output(model, g_img, Config.DEVICE, topk=4, use_weighted=True)
            Plotter.plot_attention_grid_with_marginals(
                raw, g_img, os.path.join(creative_dir, f"mixup_{cls_a}_{cls_b}.png"),
                f"{title} (Weighted)", preds, labels=lbls
            )


def main():
    if load_experiment is None:
        raise ImportError("Need utils.load_experiment")

    print(f"Loading experiment: {Config.EXP_NAME} on {Config.DEVICE}")
    _, model, _, _, _ = load_experiment(Config.EXP_NAME, model_cls=ViTForClassfication)
    model.to(Config.DEVICE)
    model.eval()

    # Data Loader
    transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=True)

    # Execution
    buckets = DataCollector.collect_buckets(model, loader, Config.DEVICE)

    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    print(f"Saving analysis to: {Config.OUTPUT_DIR}")

    run_consistency_analysis(model, buckets, Config.OUTPUT_DIR)
    run_grid_analysis(model, buckets, Config.OUTPUT_DIR)

    print("Done.")


if __name__ == "__main__":
    main()