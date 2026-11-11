import torch.nn as nn


class MSE_Distill(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mse_loss = nn.MSELoss()
        
    def forward(self,image_features,dist_image_features):
        distill_loss = (
            self.loss_mse(image_features, dist_image_features.detach()) * 1000
        )
        return distill_loss