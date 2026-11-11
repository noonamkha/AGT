from transformers import (
    DeepseekVLForConditionalGeneration,
    DeepseekVLConfig,
    DeepseekVLProcessor,
    DeepseekVLModel
    # CLIPVisionTower,
)
import torch.nn as nn
# from transformers.models.deepseek_vl.modeling_deepseek_vl import 
from deepseek_vl.models.clip_encoder import CLIPVisionTower
from .loss.distill import MSE_Distill
import torch
from einops import rearrange
# class TrainableOutput():
#     def __init__(self,clip_loss):
#         self.clip_loss = 
import inspect
import copy

class TrainDeepseekVL(nn.Module):
    def __init__(self,model):
        super().__init__() 
        self.deepseekVLModel: DeepseekVLModel = model
        self.base_vision_model:CLIPVisionTower = self.deepseekVLModel.vision_model
        self.upfc = nn.Linear(1024,2048,bias=True)
        self.downfc = nn.Linear(2048,1024,bias = True)
    
    def forward(self, *args, **kwargs):
        return self.deepseekVLModel(*args, **kwargs)
    
    def get_image_features_pure(self,pixel_values):
        image_embeds = self.base_vision_model(pixel_values)
        trainable_image_embeds = self.downfc(self.upfc(image_embeds.last_hidden_state))
        
        return trainable_image_embeds
    
    def get_image_features(self, pixel_values):
        # image_embeds = self.base_vision_model(pixel_values)
        # trainable_image_embeds = self.downfc(self.upfc(image_embeds.last_hidden_state))
        # image_embeds = self.aligner(image_embeds.last_hidden_state)
        trainable_image_embeds = self.get_image_features_pure(pixel_values)
        trainable_image_embeds = self.deepseekVLModel.aligner(trainable_image_embeds)
        return trainable_image_embeds
    
    def __getattr__(self, name):
        # return the same name function
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.deepseekVLModel, name)


class TrainVisionModel(nn.Module):
    def __init__(self,vision_model,dtype = torch.bfloat16):
        super().__init__() 
        # self.deepseekVLModel: DeepseekVLModel = model
        self.base_vision = vision_model
        # self.base_vision_model:CLIPVisionTower = self.deepseekVLModel.vision_model
        self.upfc = nn.Linear(1024,2048,bias=True,dtype = dtype)
        self.downfc = nn.Linear(2048,1024,bias = True, dtype = dtype)
    
    def forward(self,pixel_values):
        image_embeds = self.base_vision(pixel_values)
        image_embeds.last_hidden_state = self.downfc(self.upfc(image_embeds.last_hidden_state))
        # image_embeds.last_hidden_state
        # return trainable_image_embeds
        return image_embeds

class TrainableDeepseekVLGen(nn.Module):
    # def __init__(self, gen_model:DeepseekVLForConditionalGeneration):
    def __init__(self, gen_model,dtype = torch.bfloat16, is_diff = True):
        super().__init__()
        self.gen_model = gen_model
        # self.vision_model: CLIPVisionTower = self.gen_model.model.vision_model
        # self.upfc = nn.Linear(1024,2048,bias=True)
        # self.downfc = nn.Linear(2048,1024,bias = True)
        # self.gen_model.model = TrainDeepseekVL(self.gen_model.model)
        self.frozen_vision_model = self.gen_model.model.vision_model
        new_vision_model = TrainVisionModel(self.frozen_vision_model, dtype = dtype)
        new_vision_model.to(self.frozen_vision_model.device)
        self.gen_model.model.vision_model = new_vision_model
        self.aligner = self.gen_model.model.aligner
        self.distill_loss = nn.MSELoss()
        self.is_diff = is_diff
    # def get_image_embeds(self,):

    def forward(self, inputs, diff_images = None):
        '''
        diff_images is from diffusion model, obtain its embeds from ViT
        Shape of diff_images = "b n c h w -> (b n) c h w"
        '''
        # diff_images = rearrange(diff_images,"b n c h w -> (b n) c h w")
        # print(inspect.signature(self.gen_model.forward))
        output_from_gen = self.gen_model(**inputs)
        # output_from_gen = self.gen_model.forward(
        #     input_ids = inputs['input_ids'],
        #     attention_mask = inputs['attention_mask'],
        #     labels = inputs['labels'],
        #     pixel_values = inputs['pixel_values']
        # )
        
        distill_loss = None
        if self.is_diff:
            if diff_images is None:
                raise ValueError("Diffusion Images input cant not be None")
            B,N = diff_images.shape[0] // 10, 10
            image_embeds = output_from_gen.image_hidden_states
            # diff_embeds = self.frozen_vision_model(diff_images).last_hidden_state
            diff_embeds = self.aligner(self.frozen_vision_model(diff_images).last_hidden_state)
            # Do averaging
            diff_embeds = rearrange(diff_embeds,"(b n) t d -> b n t d",b = B,n = N)
            diff_embeds = diff_embeds.mean(dim = 1) # (b,t,d)

            distill_loss = self.distill_loss(image_embeds, diff_embeds.detach())
            
        gen_loss = output_from_gen.loss
        
        return gen_loss, distill_loss
    
# class TrainVisionModel(nn.Module):
#     def __init__(self, vision_model, dtype=torch.float16):
#         super().__init__()
#         # student 用的底座
#         self.base_vision = vision_model
#         # 只训练这两层（建议把 base_vision 冻结）
#         self.upfc = nn.Linear(1024, 2048, bias=True, dtype=dtype,device = self.base_vision.device)
#         self.downfc = nn.Linear(2048, 1024, bias=True, dtype=dtype,device = self.base_vision.device)

#         # 如果你希望只训练上面两层，记得冻结 base_vision
#         for p in self.base_vision.parameters():
#             p.requires_grad = False

#     def forward(self, pixel_values):
#         out = self.base_vision(pixel_values)  # BaseModelOutput(…)
#         x = out.last_hidden_state            # [B, T, 1024]
#         x = self.downfc(self.upfc(x))        # [B, T, 1024]
#         # 就地替换输出的 last_hidden_state（HF 的 ModelOutput 支持属性赋值）
#         out.last_hidden_state = x
#         return out



# class TrainableDeepseekVLGen(nn.Module):
#     def __init__(self, gen_model, dtype=torch.float16):
#         super().__init__()
#         self.gen_model = gen_model

#         # 1) 取出原始 vision（先存一份做 teacher 的“种子”）
#         orig_vision = self.gen_model.model.vision_model

#         # 2) 建 teacher: 深拷贝 + 冻结 + eval
#         self.teacher_vision = copy.deepcopy(orig_vision).eval()
#         for p in self.teacher_vision.parameters():
#             p.requires_grad = False

#         # 3) 替换 student vision 为可插拔的 TrainVisionModel（仅 up/downfc 参与训练）
#         self.gen_model.model.vision_model = TrainVisionModel(orig_vision, dtype=dtype)

#         # 4) 取 aligner（DeepSeek-VL 把视觉特征投到语言空间的投影）
#         self.aligner = self.gen_model.model.aligner

#         # 5) 蒸馏 loss
#         self.distill_loss = nn.MSELoss()

#     def forward(self, inputs, diff_images, kd_weight=0.0, expect_per_sample_images=None):
#         """
#         diff_images: 若已展平为 (B*N, C, H, W)，自动从 inputs 推 B、算 N=K/B
#         kd_weight: 蒸馏权重；=0 时不做KD梯度
#         """
#         # ----- 生成主损 -----
#         out = self.gen_model(**inputs)            # out.loss + out.image_hidden_states
#         gen_loss = out.loss

#         if kd_weight <= 0:
#             return gen_loss

#         # ----- 计算 teacher 特征（不建图）-----
#         with torch.no_grad():
#             teach = self.teacher_vision(diff_images).last_hidden_state  # [(B*N), T, Dv]
#             teach = self.aligner(teach)                                 # [(B*N), T, Dt]

#         # ----- 还原 (B, N, T, D) 并做平均 -----
#         B = inputs["pixel_values"].size(0)
#         total = diff_images.size(0)
#         N = total // B if expect_per_sample_images is None else expect_per_sample_images
#         assert B * N == total, f"diff_images 第一维={total} 不能被 B={B} 整除；请检查预处理"

#         teach = rearrange(teach, "(b n) t d -> b n t d", b=B, n=N).mean(dim=1)  # [B, T, Dt]

#         # ----- student 图像特征（已是对齐后的特征；具体字段名以 HF 返回为准）-----
#         # DeepSeek-VL 的输出里常见字段：image_hidden_states 或 image_features
#         student = out.image_hidden_states  # [B, T, Dt]（如果不是这个名，请换成实际字段）

#         # ----- 蒸馏损失 -----
#         kd = self.distill_loss(student, teach.detach())

#         return gen_loss + kd_weight * kd