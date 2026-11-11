
from typing import Optional, Union
import torch
from torch import nn
from transformers import (
    CLIPVisionModel,
    PretrainedConfig,
    GPT2LMHeadModel
)


def init_weights(module):
    if isinstance(module, nn.Linear):
        # if "linear1" in name:
        #     nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        # elif "linear2" in name:
        #     nn.init.xavier_uniform_(module.weight)
        
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

class NamCapTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers=4, num_heads=8):
        super().__init__()
        
        # 1. Project CLIP dim (512) to GPT-2 dim (768)
        self.linear_in = nn.Linear(input_dim, output_dim)
        
        # 2. Transformer Encoder to refine the 49 visual tokens
        # batch_first=True requires PyTorch >= 1.9.0
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=output_dim, 
            nhead=num_heads, 
            dim_feedforward=2048, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        # x shape: (Batch_Size, 49, CLIP_Dim)
        x = self.linear_in(x) # -> (Batch, 49, GPT2_Dim)
        x = self.transformer(x) # -> (Batch, 49, GPT2_Dim)
        return x

class NamCapProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_1 = nn.Linear(
            config.vis_config.hidden_size,
            config.txt_config.n_embd
        )
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(
            config.txt_config.n_embd, config.txt_config.n_embd
        )

    def forward(self, image_features):
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states
    

    def init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "linear_1" in name:
                    nn.init.kaiming_normal_(module.weight)
                elif "linear_2" in name:
                    nn.init.xavier_uniform_(module.weight)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

class NamCapConfig(PretrainedConfig):
    def __init__(self, vis_config=None, txt_config=None, pad_token_id=None, image_token_id=None, is_find_lr=False):
        super().__init__()
        self.vis_config = vis_config
        self.txt_config = txt_config
        self.pad_token_id = pad_token_id
        self.image_token_id = image_token_id
        self.is_find_lr = is_find_lr

class NamCapModel(nn.Module):
    base_model_prefix = ""

    def __init__(self, config, vis_model_id, txt_model_id):
        super().__init__()
        self.config = config
        self.vision_tower = CLIPVisionModel.from_pretrained(vis_model_id)
        self.projector = NamCapProjector(config=config)
        self.language_model = GPT2LMHeadModel.from_pretrained(txt_model_id)

    def get_input_embeddings(self):
        return self.language_model.transformer.get_input_embeddings()
    def get_image_features(self, pixel_values):
        image_outputs = self.vision_tower(pixel_values, output_hidden_states=True)
        last_hidden_state = image_outputs.last_hidden_state[:, 1:, :]
        image_features = self.projector(last_hidden_state)
        return image_features
    def get_placeholder_mask(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor, image_features: torch.FloatTensor
    ):
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        n_image_features = image_features.shape[0] * image_features.shape[1]
        if inputs_embeds[special_image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
            )
        return special_image_mask
    
    def craft_inputs(
        self,
        input_ids,
        pixel_values: torch.FloatTensor,
        return_vision_outputs: bool = False,
    ):
        image_outputs = self.vision_tower(pixel_values, output_hidden_states=False)
        image_features = self.projector(image_outputs.last_hidden_state[:, 1:, :])
        inputs_embeds = self.get_input_embeddings()(input_ids)
        special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features.to(inputs_embeds.dtype))
        if return_vision_outputs:
            return inputs_embeds, image_outputs
        return inputs_embeds

    def forward(self,
                input_ids: Optional[torch.LongTensor] = None,
                pixel_values: Optional[torch.FloatTensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.LongTensor] = None,
                return_vision_outputs: bool = False,):
        inputs_embeds, image_outputs = self.craft_inputs(input_ids, pixel_values, return_vision_outputs=True)
        outputs = self.language_model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            logits_to_keep=labels.shape[1]
        )
        if self.config.is_find_lr:
            logits = outputs.logits.view(-1, outputs.logits.shape[-1])
            return logits
        if return_vision_outputs:
            return outputs, image_outputs
        return outputs

    def generate(self, pixel_values, 
                do_sample=True,
                num_beams=5,
                top_p=0.9,
                temperature=0.7,
                repetition_penalty=1.0,
                no_repeat_ngram_size=2):
        image_features = self.get_image_features(pixel_values)
        attention_mask = torch.ones((image_features.shape[0], image_features.shape[1]), device=image_features.device)
        generated_ids = self.language_model.generate(
            inputs_embeds=image_features,
            attention_mask=attention_mask,
            max_new_tokens=50,
            do_sample=do_sample,
            num_beams=num_beams,
            top_p=top_p,
            temperature=temperature, 
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            use_cache=True,
            early_stopping=True,
            pad_token_id = self.config.pad_token_id
        )
        return generated_ids