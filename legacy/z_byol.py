import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class VLMAlignmentBYOL(nn.Module):
    def __init__(self, visual_encoder, hidden_dim=768, proj_dim=256, m=0.999):
        super().__init__()
        
        # 1. Student Network (The one you actually want to train)
        self.student_encoder = visual_encoder # Your VLM Visual Encoder
        self.student_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim)
        )
        # The Predictor handles the Real -> Synthetic domain gap
        self.student_predictor = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim)
        )

        # 2. Teacher Network (Momentum Copy)
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        self.teacher_projector = copy.deepcopy(self.student_projector)
        
        # Stop gradient for teacher
        for p in self.teacher_encoder.parameters(): p.requires_grad = False
        for p in self.teacher_projector.parameters(): p.requires_grad = False
        
        self.m = m  # Momentum coefficient

    @torch.no_grad()
    def _update_momentum_teacher(self):
        """Updates teacher weights: theta_t = m * theta_t + (1-m) * theta_s"""
        for param_q, param_k in zip(self.student_encoder.parameters(), self.teacher_encoder.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        for param_q, param_k in zip(self.student_projector.parameters(), self.teacher_projector.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    def forward(self, img_real, img_syn):
        # --- Student Branch (Real) ---
        real_feat = self.student_encoder(img_real) # This is what you use for Captioning later
        real_proj = self.student_projector(real_feat)
        real_pred = self.student_predictor(real_proj) # Prediction of synthetic target

        # --- Teacher Branch (Synthetic) ---
        with torch.no_grad():
            self._update_momentum_teacher() # Update teacher before forward
            syn_feat = self.teacher_encoder(img_syn)
            syn_proj = self.teacher_projector(syn_feat)

        # --- Loss Calculation (Cosine Similarity) ---
        # Normalize to unit sphere
        real_pred_norm = F.normalize(real_pred, dim=-1)
        syn_proj_norm = F.normalize(syn_proj, dim=-1)
        
        # BYOL Loss: 2 - 2 * cosine_similarity
        loss_align = 2 - 2 * (real_pred_norm * syn_proj_norm).sum(dim=-1).mean()

        return loss_align, real_feat