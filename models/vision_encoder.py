import torch.nn as nn

class VisionDifTower(nn.Module):
    def __init__(self, vision_model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vision_model = vision_model
        self.upfc = nn.Linear(1024,2048,bias=True)
        self.downfc = nn.Linear(2048,1024,bias = True)
        
    def forward(self,images):
        embeds = self.vision_model(images)
        return self.downfc(self.upfc(embeds))