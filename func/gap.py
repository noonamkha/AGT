import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig,
    get_cosine_schedule_with_warmup,
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    AutoModel,
    set_seed,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
    CLIPTokenizerFast,
    CLIPProcessor
)
import copy

from datetime import datetime
from peft import (
    LoraConfig,
    get_peft_model,
)
from func.random_seed import fix_seed
import torch.nn.functional as F
import torch.nn as nn
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import collate_fn_clip
from hyperparam import *
from lightning.fabric import Fabric
from functools import partial
import math
from safetensors.torch import save_file, save_model, load_file
from models.custom import CustomLlavaForConditionalGeneration, CustomCLIPTextModelWithProjection, CustomCLIPVisionModelWithProjection
from tqdm import tqdm
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel
)

from dataclasses import dataclass, asdict
from pprint import pprint
import numpy as np
import matplotlib.pyplot as plt
import umap


os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def analyze_modality_geometry(all_img_feats, all_text_feats):
    """
    Computes Modality Gap, Alignment, and Uniformity metrics.
    
    Args:
        visual_encoder: Your trained Student Visual Encoder.
        text_encoder: The frozen text encoder (e.g., CLIP text encoder or LLM embedding lookup).
        dataloader: Validation dataloader yielding (images, texts).
        device: 'cuda' or 'cpu'.
        
    Returns:
        dict: Contains 'modality_gap', 'alignment', 'uniformity_visual', 'uniformity_text'
    """
    visual_encoder.eval()
    # If text_encoder is a full LLM, you might need a wrapper to extract just the sentence embedding
    # text_encoder.eval() 
    
    all_img_feats = []
    all_text_feats = []

    print("Extracting features for geometric analysis...")
    with torch.no_grad():
        for images, texts in tqdm(dataloader):
            images = images.to(device)
            
            # 1. Extract Visual Features (Student)
            # Assuming output shape [Batch, Hidden_Dim]
            # If your encoder outputs grid features [B, N, D], pool them (e.g., mean pooling)
            img_feats = visual_encoder(images)
            if len(img_feats.shape) > 2: 
                img_feats = img_feats.mean(dim=1) 
            
            # 2. Extract Text Features (Ground Truth)
            # Tokenize texts based on your model's requirement
            # text_inputs = tokenizer(texts).to(device)
            # text_feats = text_encoder(text_inputs)
            # For demo purposes, we assume text_feats are already available or easily extracted:
            text_feats = text_encoder(texts) # Placeholder for actual call
            
            # 3. Normalize features (Crucial for geometry analysis)
            img_feats = F.normalize(img_feats, dim=-1)
            text_feats = F.normalize(text_feats, dim=-1)
            
            all_img_feats.append(img_feats.cpu())
            all_text_feats.append(text_feats.cpu())

    # Concatenate all batches
    all_img_feats = torch.cat(all_img_feats, dim=0)
    all_text_feats = torch.cat(all_text_feats, dim=0)

    
    all_img_feats = F.normalize(all_img_feats, dim=-1)
    all_text_feats = F.normalize(all_text_feats, dim=-1)

    # --- Metric 1: Modality Gap Distance ---
    # Defined as the Euclidean distance between the centroids of image and text clusters
    img_centroid = all_img_feats.mean(dim=0)
    text_centroid = all_text_feats.mean(dim=0)
    modality_gap = torch.norm(img_centroid - text_centroid, p=2).item()

    # --- Metric 2: Alignment (Wang & Isola) ---
    # Expected distance between positive pairs (lower is better)
    # alignment = E[ ||f(x) - f(y)||^2 ]
    alignment_loss = (all_img_feats - all_text_feats).norm(p=2, dim=1).pow(2).mean().item()

    # --- Metric 3: Uniformity (Wang & Isola) ---
    # Measures how well features are distributed (lower is better)
    # Log expectation of e^(-2 * ||x-y||^2)
    def compute_uniformity(x, t=2):
        # Subsample to avoid O(N^2) memory issues on large datasets
        if x.shape[0] > 2000:
            idx = torch.randperm(x.shape[0])[:2000]
            x = x[idx]
        pdist = torch.pdist(x).pow(2).mul(-t).exp().mean().log()
        return pdist.item()

    uni_visual = compute_uniformity(all_img_feats)
    uni_text = compute_uniformity(all_text_feats)

    results = {
        "modality_gap": modality_gap,
        "alignment_loss": alignment_loss,
        "uniformity_visual": uni_visual,
        "uniformity_text": uni_text
    }
    
    return results


def compute_modality_gap(image_features, text_features, normalize=True):
    """
    Computes the Geometric Modality Gap as defined in Liang et al. (NeurIPS 2022).
    
    Args:
        image_features (torch.Tensor): Shape (N, D) where N is number of samples.
        text_features (torch.Tensor): Shape (N, D).
        normalize (bool): If True, projects embeddings onto the unit hypersphere 
                          (standard for CLIP/VLM spaces) before calculating centroids.
    
    Returns:
        gap_distance (float): The Euclidean distance between the two centroids.
        gap_vector (torch.Tensor): The vector pointing from text centroid to image centroid.
    """
    # 1. Normalize features (Crucial for cosine-based spaces like CLIP/SigLIP)
    if normalize:
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

    # 2. Compute Centroids (Mean of the distributions)
    # Shape: (D,)
    image_centroid = torch.mean(image_features, dim=0)
    text_centroid = torch.mean(text_features, dim=0)

    # 3. Compute the Gap Vector
    gap_vector = image_centroid - text_centroid

    # 4. Compute Euclidean Distance (L2 Norm)
    gap_distance = torch.norm(gap_vector, p=2).item()

    return gap_distance, gap_vector

def measure_modality_gap(image_features, text_features):
    """
    Calculates the geometric Modality Gap between image and text features.
    
    Args:
        image_features (torch.Tensor): Shape (N, D) - Batch of image embeddings.
        text_features (torch.Tensor): Shape (N, D) - Batch of paired text embeddings.
        
    Returns:
        float: The Euclidean distance between the modality centroids.
        float: The Cosine similarity between the modality centroids.
    """
    
    # 1. Normalize features to project onto the hypersphere (Standard VLM practice)
    #    This ensures we are measuring alignment, not magnitude differences.
    image_features = F.normalize(image_features, p=2, dim=1)
    text_features = F.normalize(text_features, p=2, dim=1)
    
    # 2. Compute the Centroids (Mean vectors) for each modality
    #    Shape becomes (D,)
    image_centroid = torch.mean(image_features, dim=0)
    text_centroid = torch.mean(text_features, dim=0)
    
    # 3. Compute Euclidean Distance (The "Gap")
    #    Delta_gap = || mean(V) - mean(T) ||_2
    diff_vector = image_centroid - text_centroid
    gap_distance = torch.norm(diff_vector, p=2).item()
    
    # 4. (Optional) Compute Cosine Similarity between centroids
    #    This gives an angular perspective (1.0 is perfect alignment)
    #    Note: We re-normalize the centroids because the mean of normalized vectors 
    #          is not necessarily normalized (it points inside the sphere).
    cos_sim = F.cosine_similarity(
        image_centroid.unsqueeze(0), 
        text_centroid.unsqueeze(0)
    ).item()
    
    return gap_distance, cos_sim

def plot_modality_gap_umap(img_feats, text_feats, num_samples=1000, title="Modality Gap (UMAP)"):
    """
    Visualizes the alignment between Image and Text representations using UMAP.
    
    Args:
        img_feats (torch.Tensor or np.array): [N, D] Image embeddings.
        text_feats (torch.Tensor or np.array): [N, D] Text embeddings.
        num_samples (int): Number of points to sample for the plot (to avoid overcrowding).
        title (str): Title for the plot.
    """
    # 1. Convert to numpy if they are Tensors
    if isinstance(img_feats, torch.Tensor):
        img_feats = img_feats.float().detach().cpu().numpy()
    if isinstance(text_feats, torch.Tensor):
        text_feats = text_feats.float().detach().cpu().numpy()
        
    # 2. Subsample for clarity and speed
    # We use the same indices for both so we keep paired data together if possible
    # though for global distribution analysis, random independent sampling is also fine.
    total_samples = len(img_feats)
    if total_samples > num_samples:
        idx = np.random.choice(total_samples, size=num_samples, replace=False)
        img_subset = img_feats[idx]
        text_subset = text_feats[idx]
    else:
        img_subset = img_feats
        text_subset = text_feats

    # 3. Concatenate for the reducer
    combined_data = np.concatenate([img_subset, text_subset], axis=0)
    
    # Create labels: 0 for Image, 1 for Text
    labels = np.array([0] * len(img_subset) + [1] * len(text_subset))
    
    # 4. Initialize and Fit UMAP
    # metric='cosine' is crucial for high-dim semantic spaces (like CLIP/LLM embeddings)
    print(f"Fitting UMAP on {len(combined_data)} samples...")
    reducer = umap.UMAP(
        n_neighbors=15,    # Controls local vs global structure (15-50 is typical)
        min_dist=0.1,      # Controls how tightly points are packed
        metric='cosine',   # Use cosine distance for semantic embeddings
        random_state=42    # For reproducibility
    )
    embedding = reducer.fit_transform(combined_data)
    
    # 5. Plotting
    plt.figure(figsize=(10, 8), dpi=100)
    
    # Scatter plot for Images
    plt.scatter(
        embedding[labels == 0, 0], 
        embedding[labels == 0, 1], 
        c='#1f77b4',       # Blue
        alpha=0.6, 
        s=15, 
        label='Real Images (Visual Space)'
    )
    
    # Scatter plot for Texts
    plt.scatter(
        embedding[labels == 1, 0], 
        embedding[labels == 1, 1], 
        c='#ff7f0e',       # Orange
        alpha=0.6, 
        s=15, 
        label='Ground Truth Text (Text Space)'
    )

    # Optional: Draw lines between pairs to visualize individual alignment
    # Only draw lines for a few pairs to avoid clutter
    num_lines = 20
    for i in range(num_lines):
        start = embedding[i]          # Image point
        end = embedding[i + len(img_subset)]  # Corresponding Text point
        plt.plot([start[0], end[0]], [start[1], end[1]], color='gray', alpha=0.3, linewidth=0.8)

    plt.title(title, fontsize=14)
    plt.legend(loc='upper right')
    plt.axis('off') # Remove axis ticks for a cleaner look
    plt.tight_layout()
    # plt.show()
    
    # Save to the current directory instead of popping up a window
    plt.savefig("modality_gap_umap.png", dpi=300)
    print("Plot saved to 'modality_gap_umap.png'")
# --- Usage Example ---
# Assuming you ran the 'analyze_modality_geometry' function from the previous step:
# plot_modality_gap_umap(img_emb, text_emb, num_samples=2000, title="Baseline Modality Gap")

def plot_comparison_umap(dataset, baseline_img_feats, method_img_feats, text_feats, num_samples=1000, title="Modality Gap Comparison"):
    """
    Visualizes Baseline vs. Method vs. Text to show alignment improvement.
    
    Args:
        baseline_img_feats: [N, D] Features from standard/frozen encoder.
        method_img_feats:   [N, D] Features from your aligned encoder.
        text_feats:         [N, D] Ground truth text features.
    """
    
    # 1. Helper to cast and convert
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.float().detach().cpu().numpy() # Cast to float32!
        return x

    # norm_shape = text_feats.shape[-1]
    # text_feats = F.layer_norm(text_feats, normalized_shape=[norm_shape])
    # baseline_img_feats = F.layer_norm(baseline_img_feats, normalized_shape=[norm_shape])
    # method_img_feats = F.layer_norm(method_img_feats, normalized_shape=[norm_shape])

    text_feats = F.normalize(text_feats, p=2, dim=1)
    baseline_img_feats = F.normalize(baseline_img_feats, p=2, dim=1)
    method_img_feats = F.normalize(method_img_feats, p=2, dim=1)

    baseline = to_numpy(baseline_img_feats)
    method = to_numpy(method_img_feats)
    text = to_numpy(text_feats)
    
    # 2. Subsample (Align indices to keep pairs valid)
    # We assume all 3 inputs correspond to the same dataset order
    total_samples = len(baseline)
    if total_samples > num_samples:
        idx = np.random.choice(total_samples, size=num_samples, replace=False)
        baseline = baseline[idx]
        method = method[idx]
        text = text[idx]
    
    # 3. Concatenate all data
    # Order: Baseline (0), Method (1), Text (2)
    combined_data = np.concatenate([baseline, method, text], axis=0)
    
    # Create labels
    # 0 = Baseline, 1 = Method, 2 = Text
    labels = np.array([0]*len(baseline) + [1]*len(method) + [2]*len(text))
    
    # 4. Fit UMAP
    # We fit on ALL data so they share the same projection space
    print(f"Fitting UMAP on {len(combined_data)} samples (this may take a moment)...")
    reducer = umap.UMAP(
        n_neighbors=20,    # Slightly higher for better global structure
        min_dist=0.1, 
        metric='cosine', 
        random_state=42
    )
    embedding = reducer.fit_transform(combined_data)
    
    # 5. Plotting
    plt.figure(figsize=(12, 10), dpi=120)
    
    # Plot Baseline (Blue)
    plt.scatter(
        embedding[labels == 0, 0], embedding[labels == 0, 1],
        c='cornflowerblue', alpha=0.5, s=20, label='Baseline Image'
    )
    
    # Plot Your Method (Green)
    # Ideally, these should be closer to Orange than Blue is
    plt.scatter(
        embedding[labels == 1, 0], embedding[labels == 1, 1],
        c='mediumseagreen', alpha=0.6, s=20, label='Ours (Aligned Image)'
    )
    
    # Plot Text Target (Orange)
    plt.scatter(
        embedding[labels == 2, 0], embedding[labels == 2, 1],
        c='darkorange', alpha=0.6, s=20, label='Text Target'
    )

    # Optional: Draw arrows for the first few samples to show the "shift"
    # Arrow from Baseline -> Method (Did the image feature move toward text?)
    for i in range(10): # Just 10 to avoid clutter
        # Coordinates
        base_pt = embedding[i]                  # Baseline
        meth_pt = embedding[i + len(baseline)]  # Method
        text_pt = embedding[i + len(baseline) + len(method)] # Text
        
        # Draw Arrow: Baseline -> Method
        plt.arrow(
            base_pt[0], base_pt[1], 
            meth_pt[0] - base_pt[0], meth_pt[1] - base_pt[1], 
            color='gray', alpha=0.5, width=0.02, head_width=0.2
        )

    plt.title(title, fontsize=16)
    plt.legend(fontsize=12)
    # plt.axis('off')
    plt.tight_layout()
    
    # Save output
    filename = f"{dataset}_gap_comparison.png"
    plt.savefig(filename)
    print(f"Plot saved to {filename}")
    # plt.show() # Uncomment if running locally with a screen




@torch.no_grad()
def run_gap(
        dataset="flickr30k-karpathy",
        batch_size=128,
        model_name="llava-lora-pooler-1",
        epoch="epoch_0"
    ):
    for name, value in locals().items():
        print(f"{name}: {value}")
    fabric = Fabric(accelerator="cuda", devices=[0], precision='bf16-true',strategy="auto")
    fabric.launch()
    set_seed(42)
    fabric.seed_everything(42)

    model_id = "openai/clip-vit-large-patch14-336"
    model_path = os.path.join(CHECKPOINTS_FOLDER, model_name, epoch)
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=True)
    # test_dataset = CLIPDataset(dataset=f"namkha1032/{dataset}", split="test", processor=processor)
    test_dataset = load_dataset(f"namkha1032/{dataset}", split="test")
    num_workers = 0 if 'debugpy' in sys.modules else 2
    test_loader = DataLoader(
        test_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        num_workers=num_workers,
        collate_fn=lambda x: collate_fn_clip(x, processor),
        # collate_fn=DataCollatorWithPadding(tokenizer=processor.tokenizer),
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)

    
    with fabric.init_module():
        clip_text = CLIPTextModelWithProjection.from_pretrained(model_id)
        clip_vision_base = CLIPVisionModelWithProjection.from_pretrained(model_id)
        clip_vision = CLIPVisionModelWithProjection.from_pretrained(model_id)
        # clip_text = CustomCLIPTextModelWithProjection.from_pretrained(model_id)
        # clip_vision = CustomCLIPVisionModelWithProjection.from_pretrained(model_id)
        if model_name != "":
            is_lora = os.path.isfile(os.path.join(model_path, "adapter_config.json"))
            weight_file = "adapter_model.safetensors" if is_lora else "mylayer.safetensors"
            weights = load_file(os.path.join(model_path, weight_file))
            if is_lora:
                lora_config = LoraConfig.from_pretrained(model_path)
                # new_target_modules = {module_name.replace("vision_tower.", "") for module_name in lora_config.target_modules if "vision_tower" in module_name}
                # lora_config.target_modules = new_target_modules
                clip_vision = PeftModel(clip_vision, lora_config)
                new_weights = dict()
                for key, value in weights.items():
                    if "vision_tower" in key:
                        new_key = key.replace("base_model.model.model.vision_tower.", "base_model.model.")
                        if "default" not in new_key:
                            new_key = new_key.replace(".weight", ".default.weight")
                        new_weights[new_key] = value
                clip_vision.load_state_dict(new_weights, strict=False)
        


    clip_text, clip_vision, clip_vision_base = fabric.setup(clip_text, clip_vision, clip_vision_base)
    test_loader = fabric.setup_dataloaders(test_loader)

    
    clip_text.eval()
    clip_vision.eval()
    with torch.inference_mode():
        all_txt_feats = []
        all_img_feats = []
        all_img_bases = []
        total_len = len(test_loader)
        for test_idx, batch in enumerate(tqdm(test_loader)):
            text_features = clip_text(batch['input_ids'], output_hidden_states=True)['text_embeds']
            visual_features = clip_vision(batch['pixel_values'], output_hidden_states=True)['image_embeds']
            visual_features_base = clip_vision_base(batch['pixel_values'], output_hidden_states=True)['image_embeds']
            
            all_txt_feats.append(text_features.cpu())
            all_img_feats.append(visual_features.cpu())
            all_img_bases.append(visual_features_base.cpu())
            # print(f"Done {test_idx} / {total_len}")
            pass
        all_img_feats = torch.cat(all_img_feats, dim=0)
        all_txt_feats = torch.cat(all_txt_feats, dim=0)
        all_img_bases = torch.cat(all_img_bases, dim=0)
        gap_dis_method, cos_sim_method = measure_modality_gap(all_img_feats, all_txt_feats)
        gap_dis_base, cos_sim_base = measure_modality_gap(all_img_bases, all_txt_feats)
        print(f"gap_dis_method: {gap_dis_method}, cos_sim_method: {cos_sim_method}")
        print(f"gap_dis_base: {gap_dis_base}, cos_sim_base: {cos_sim_base}")

        evaluate_modality_gap(all_txt_feats, all_img_bases, all_img_feats)
        plot_comparison_umap(dataset, all_img_bases, all_img_feats, all_txt_feats)
        pass



@dataclass
class ModalityGap:
    dataset: any="flickr30k-karpathy"
    batch_size: any=128
    model_name: any="llava-lora-pooler-1"
    epoch:any ="epoch_0"
    devices: any =(0,)
    model_id: any = "openai/clip-vit-large-patch14-336"
    model_base: any=""
    model_name: any="llava-lora-pooler-1"
    # ------------------------
    clip_text: any = None
    clip_vision_base: any = None
    clip_vision_ours: any = None

    def __post_init__(self):
        # self.accumulated_steps = self.effective_batch_size // self.batch_size
        # self.enc_layer = self.encoder_range[1] if not self.enc_layer else self.enc_layer
        for key, value in asdict(self).items():
            print(f"{key}: {value}")
        print("------------------------------------------\n")

    def draw_umap(self, e_txt, e_img_base, e_img_ours, title):
        pass
        # ==========================================
        # Analysis 2: UMAP Visualization (Figure 3 in Paper)
        # ==========================================
        print("\nGenerating UMAP Visualization...")
        
        # Combine data for UMAP projection
        # Order: [Text, Baseline Image, Student Image]

        combined_embeds = torch.cat([
            e_txt, 
            e_img_base, 
            e_img_ours
        ], dim=0).numpy()
        
        n_samples = e_txt.shape[0]
        
        # Create labels for plotting
        # 0: Text (Blue), 1: Baseline (Red), 2: Student (Green)
        labels = np.array(
            [0] * n_samples + 
            [1] * n_samples + 
            [2] * n_samples
        )
        
        # Fit UMAP
        neighbor=100
        reducer = umap.UMAP(n_neighbors=neighbor, min_dist=0.1, metric='cosine', random_state=42)

        embedding_2d = reducer.fit_transform(combined_embeds)
        
        # Plotting
        plt.figure(figsize=(10, 8))
        
        # Scatter plot for each type
        # Text (Blue)
        plt.scatter(embedding_2d[labels==0, 0], embedding_2d[labels==0, 1], 
                    c='blue', alpha=0.3, s=10, label='Text Embeddings')
        
        # Baseline Image (Red)
        plt.scatter(embedding_2d[labels==1, 0], embedding_2d[labels==1, 1], 
                    c='red', alpha=0.3, s=10, label='Baseline Image Embeddings')
        
        # Student Image (Green) - "Mapped"
        plt.scatter(embedding_2d[labels==2, 0], embedding_2d[labels==2, 1], 
                    c='green', alpha=0.3, s=10, label='Our Image Embeddings')
        
        plt.title(title)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        
        save_path = f"{title}-{neighbor}.png"
        plt.savefig(save_path)
        print(f"UMAP plot saved to {save_path}")
        # plt.show()

    def evaluate_modality_gap(
        self,
        e_txt, 
        e_img_base, 
        e_img_ours, 
    ):
        def center_embeddings(embeddings):
            """
            Paper Section 3.2: The paper notes that subtracting the mean vector 
            helps center the embeddings for better alignment analysis [cite: 175-176].
            """
            mean_vec = torch.mean(embeddings, dim=0, keepdim=True)
            return embeddings - mean_vec

        def normalize_embeddings(embeddings):
            """
            L2 normalization ensures consistent magnitude[cite: 174].
            """
            return F.normalize(embeddings, p=2, dim=1)

        def get_cosine_sim(a, b):
            """
            Computes average cosine similarity between two sets of aligned embeddings.
            Assumes a and b are already L2 normalized.
            """
            # Dot product of normalized vectors is cosine similarity
            sim = F.cosine_similarity(a, b, dim=-1).mean().item()
            # sim = torch.sum(a * b, dim=1).mean().item()
            return sim

        # ==========================================
        # Preprocessing (Centering & Normalization)
        # ==========================================
        # As per "Diffusion Bridge" Section 4.1, we center embeddings for analysis 
        e_txt_centered = center_embeddings(e_txt)
        e_img_base_centered = center_embeddings(e_img_base)
        e_img_ours_centered = center_embeddings(e_img_ours)

        # norm only
        e_txt_norm = normalize_embeddings(e_txt)
        e_img_base_norm = normalize_embeddings(e_img_base)
        e_img_ours_norm = normalize_embeddings(e_img_ours)
        
        # L2 Normalize for Cosine Similarity
        e_txt_centered_norm = normalize_embeddings(e_txt_centered)
        e_img_base_centered_norm = normalize_embeddings(e_img_base_centered)
        e_img_ours_centered_norm = normalize_embeddings(e_img_ours_centered)

        # ==========================================
        # Analysis 1: Cosine Similarity Table (Table 1 in Paper)
        # ==========================================
        print("\n=== Cosine Similarity Analysis [cite: 256] ===")
        
        sim_text_centerd = get_cosine_sim(e_txt_centered_norm, e_txt_centered_norm)
        sim_base_centered = get_cosine_sim(e_txt_centered_norm, e_img_base_centered_norm)
        sim_ours_centerd = get_cosine_sim(e_txt_centered_norm, e_img_ours_centered_norm)
        
        sim_text_norm = get_cosine_sim(e_txt_norm, e_txt_norm)
        sim_base_norm = get_cosine_sim(e_txt_norm, e_img_base_norm)
        sim_ours_norm = get_cosine_sim(e_txt_norm, e_img_ours_norm)

        # print(f"(a) Baseline Gap (Text · Original Image): {sim_baseline:.4f}")
        # print(f"(b) Your Method  (Text · Student Image):  {sim_student:.4f}")
        # print(f"(c) Upper Bound  (Text · Text):           {sim_text_self:.4f}")

        print(f"Base Sim Centered: {sim_base_centered:.4f}")
        print(f"Ours Sim Centered: {sim_ours_centerd:.4f}")
        print(f"Text Sim Centered: {sim_text_centerd:.4f}")

        print(f"Base Sim Norm: {sim_base_norm:.4f}")
        print(f"Ours Sim Norm: {sim_ours_norm:.4f}")
        print(f"Text Sim Norm: {sim_text_norm:.4f}")
        
        # print("-" * 30)
        # if sim_student > sim_baseline:
        #     print(f"SUCCESS: Modality Gap reduced by {sim_student - sim_baseline:.4f}")
        # else:
        #     print("WARNING: Student model did not reduce the modality gap.")
        # self.draw_umap(e_txt_centered, e_img_base_centered, e_img_ours_centered, title=f"{self.dataset}-centered")
        self.draw_umap(e_txt_norm, e_img_base_norm, e_img_ours_norm, title=f"{self.dataset}-norm")
        # self.draw_umap(e_txt_centered_norm, e_img_base_centered_norm, e_img_ours_centered_norm, title=f"{self.dataset}-centered-norm")

    def load_fabric(self):
        fabric = Fabric(accelerator="cuda", devices=self.devices, precision='bf16-true',strategy="auto")
        fabric.launch()
        set_seed(42)
        fabric.seed_everything(42)
        return fabric

    def load_lora(self, model_load):
        original_model = CLIPVisionModelWithProjection.from_pretrained(self.model_id)
        model_path = os.path.join(CHECKPOINTS_FOLDER, model_load, self.epoch)
        is_lora = os.path.isfile(os.path.join(model_path, "adapter_config.json"))
        weight_file = "adapter_model.safetensors" if is_lora else "mylayer.safetensors"
        weights = load_file(os.path.join(model_path, weight_file))
        if is_lora:
            lora_config = LoraConfig.from_pretrained(model_path)
            # new_target_modules = {module_name.replace("vision_tower.", "") for module_name in lora_config.target_modules if "vision_tower" in module_name}
            # lora_config.target_modules = new_target_modules
            original_model = PeftModel(original_model, lora_config)
            new_weights = dict()
            for key, value in weights.items():
                if "vision_tower" in key:
                    new_key = key.replace("base_model.model.model.vision_tower.", "base_model.model.")
                    if "default" not in new_key:
                        new_key = new_key.replace(".weight", ".default.weight")
                    new_weights[new_key] = value
            original_model.load_state_dict(new_weights, strict=False)
            return original_model

    def load_models(self):

        self.clip_text = CLIPTextModelWithProjection.from_pretrained(self.model_id)

        if self.model_name != "":
            self.clip_vision_ours = self.load_lora(self.model_name)
        else:
            self.clip_vision_ours = CLIPVisionModelWithProjection.from_pretrained(self.model_id)
        if self.model_base != "":
            self.clip_vision_base = self.load_lora(self.model_base)
        else:
            self.clip_vision_base = CLIPVisionModelWithProjection.from_pretrained(self.model_id)

    def run_gap(self):
        fabric = self.load_fabric()
        processor = CLIPProcessor.from_pretrained(self.model_id, use_fast=True)
        # test_dataset = CLIPDataset(dataset=f"namkha1032/{dataset}", split="test", processor=processor)
        test_dataset = load_dataset(f"namkha1032/{self.dataset}", split="test")
        num_workers = 0 if 'debugpy' in sys.modules else 2
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            num_workers=num_workers,
            collate_fn=lambda x: collate_fn_clip(x, processor),
            # collate_fn=DataCollatorWithPadding(tokenizer=processor.tokenizer),
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)

        with fabric.init_module():
            self.load_models()

        


        self.clip_text, self.clip_vision_base, self.clip_vision_ours = fabric.setup(self.clip_text, self.clip_vision_base, self.clip_vision_ours)
        test_loader = fabric.setup_dataloaders(test_loader)

        
        self.clip_text.eval()
        self.clip_vision_base.eval()
        self.clip_vision_ours.eval()

        with torch.inference_mode():
            all_txt = []
            all_img_base = []
            all_img_ours = []
            total_len = len(test_loader)
            for test_idx, batch in enumerate(tqdm(test_loader)):
                text_features = self.clip_text(batch['input_ids'], output_hidden_states=False)['text_embeds']
                vision_features_base = self.clip_vision_base(batch['pixel_values'], output_hidden_states=False)['image_embeds']
                vision_features_ours = self.clip_vision_ours(batch['pixel_values'], output_hidden_states=False)['image_embeds']
                
                all_txt.append(text_features.cpu())
                all_img_base.append(vision_features_base.cpu())
                all_img_ours.append(vision_features_ours.cpu())
                # print(f"Done {test_idx} / {total_len}")
                pass
            all_txt = torch.cat(all_txt, dim=0)
            all_img_base = torch.cat(all_img_base, dim=0)
            all_img_ours = torch.cat(all_img_ours, dim=0)
            # gap_dis_method, cos_sim_method = measure_modality_gap(all_img_feats, all_txt_feats)
            # gap_dis_base, cos_sim_base = measure_modality_gap(all_img_bases, all_txt_feats)
            # print(f"gap_dis_method: {gap_dis_method}, cos_sim_method: {cos_sim_method}")
            # print(f"gap_dis_base: {gap_dis_base}, cos_sim_base: {cos_sim_base}")

            self.evaluate_modality_gap(all_txt, all_img_base, all_img_ours)
            # plot_comparison_umap(dataset, all_img_bases, all_img_feats, all_txt_feats)
            pass



if __name__ == "__main__":
    with log_wrap():
        Fire(ModalityGap)
