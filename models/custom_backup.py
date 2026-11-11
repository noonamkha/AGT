
from typing import Optional, Union
import torch
from torch import nn
from dataclasses import dataclass, asdict
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaModel,
    LlavaConfig,
    get_cosine_schedule_with_warmup,
    DataCollatorForSeq2Seq,
    AutoModel,
    set_seed,
    CLIPVisionModelWithProjection,
    CLIPTextModelWithProjection,
    CLIPVisionConfig,
    CLIPTextConfig,
    CLIPVisionModel,
    PretrainedConfig,
    GPT2LMHeadModel,
    PreTrainedModel
)

from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.clip.modeling_clip import CLIPVisionModelOutput, CLIPTextModelOutput
from transformers.utils.generic import ModelOutput
class SimpleLayer(nn.Module):
    def __init__(
        self,
        in_out_dim,
        scale_factor=4,
    ):
        super().__init__()
        hidden_dim = int(in_out_dim * scale_factor)
        self.linear1 = nn.Linear(in_out_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.act = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, in_out_dim)
        pass

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.linear1(hidden_states)
        x = self.layer_norm(x)
        x = self.act(x)
        x = self.linear2(x)

        assert not torch.isnan(x).any(), "Output contains NaN"
        assert not torch.isinf(x).any(), "Output contains infinite values"
        
        return x

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "linear1" in name:
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                elif "linear2" in name:
                    nn.init.xavier_uniform_(module.weight)
                
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # def _init_weights(self, module):
    #     # for module in self.modules():
    #     if isinstance(module, nn.Linear):
    #         nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
    #         if module.bias is not None:
    #             nn.init.zeros_(module.bias)
    #     elif isinstance(module, nn.LayerNorm):
    #         nn.init.ones_(module.weight)
    #         nn.init.zeros_(module.bias)
    # def _initialize_weights(self):
    #     for module in self.modules():
    #         if isinstance(module, nn.Linear):
    #             torch.nn.init.xavier_uniform_(module.weight)
    #             if module.bias is not None:
    #                 torch.nn.init.zeros_(module.bias)
    #         elif isinstance(module, nn.LayerNorm):
    #             torch.nn.init.ones_(module.weight)
    #             torch.nn.init.zeros_(module.bias)

@dataclass
class CustomBaseModelOutputWithPooling(ModelOutput):
    """
    Base class for model's outputs that also contains a pooling of the last hidden states.

    Args:
        last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Sequence of hidden-states at the output of the last layer of the model.
        pooler_output (`torch.FloatTensor` of shape `(batch_size, hidden_size)`):
            Last layer hidden-state of the first token of the sequence (classification token) after further processing
            through the layers used for the auxiliary pretraining task. E.g. for BERT-family of models, this returns
            the classification token after processing through a linear layer and a tanh activation function. The linear
            layer weights are trained from the next sentence prediction (classification) objective during pretraining.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
    """

    last_hidden_state: Optional[torch.FloatTensor] = None
    pooler_output: Optional[torch.FloatTensor] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None
    student_output: any = None

class CustomCLIPVisionModel(CLIPVisionModel):
    def __init__(self, config: CLIPVisionConfig):
        super().__init__(config)
        self.mylayer = SimpleLayer(in_out_dim=1024)
        pass
    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = True,
        interpolate_pos_encoding: bool = False
    ) -> BaseModelOutputWithPooling:

        vision_output = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        predictor_output = self.mylayer(vision_output.last_hidden_state)
        new_output = CustomBaseModelOutputWithPooling(
            **vision_output, 
            student_output=predictor_output
        )
        return new_output
        pass
    
class CustomCLIPVisionModelWithProjection(CLIPVisionModelWithProjection):
    def __init__(self, config: CLIPVisionConfig):
        super().__init__(config)
        # self.mylayer = GLULayer(in_out_dim=1024)
    
    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ):

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        # pooled_output = vision_outputs.pooler_output
        pooled_output = vision_outputs.hidden_states[-1][:,0,:]
        image_embeds = self.visual_projection(pooled_output)

        return CLIPVisionModelOutput(
            image_embeds=image_embeds,
            last_hidden_state=vision_outputs.last_hidden_state,
            hidden_states=vision_outputs.hidden_states,
            attentions=vision_outputs.attentions,
        )

class CustomCLIPTextModelWithProjection(CLIPTextModelWithProjection):
    def __init__(self, config: CLIPTextConfig):
        super().__init__(config)
        # self.mylayer = GLULayer(in_out_dim=1024)
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ):
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        pooled_output = text_outputs.pooler_output
        # pooled_output = text_outputs.hidden_states[-1][:,0,:]
        text_embeds = self.text_projection(pooled_output)

        return CLIPTextModelOutput(
            text_embeds=text_embeds,
            last_hidden_state=text_outputs.last_hidden_state,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
        )

class CustomLlavaModel(LlavaModel):
    def __init__(self, config: LlavaConfig):
        super().__init__(config)
        self.vision_tower = CustomCLIPVisionModel(config.vision_config)
        pass

class CustomLlavaForConditionalGeneration(LlavaForConditionalGeneration):
    def __init__(self, config: LlavaConfig):
        super().__init__(config)
        self.model = CustomLlavaModel(config)
        # self.model.vision_tower = CustomCLIPVisionModel(config.vision_config)
        pass

    @property
    def mylayer(self):
        return self.model.vision_tower.mylayer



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
    def __init__(self, vis_config=None, txt_config=None, pad_token_id=None, image_token_id=None):
        super().__init__()
        self.vis_config = vis_config
        self.txt_config = txt_config
        self.pad_token_id = pad_token_id
        self.image_token_id = image_token_id

class NamCapModel(nn.Module):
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
        pixel_values: torch.FloatTensor
    ):
        image_features = self.get_image_features(pixel_values)
        inputs_embeds = self.get_input_embeddings()(input_ids)
        special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
        inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
        return inputs_embeds

    def forward(self, 
                input_ids: Optional[torch.LongTensor] = None,
                pixel_values: Optional[torch.FloatTensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.LongTensor] = None,):
        inputs_embeds = self.craft_inputs(input_ids, pixel_values)
        outputs = self.language_model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            logits_to_keep=labels.shape[1]
        )
        return outputs

    def generate(self, pixel_values):
        image_features = self.get_image_features(pixel_values)
        attention_mask = torch.ones((image_features.shape[0], image_features.shape[1]), device=image_features.device)
        # generated_ids = self.language_model.generate(
        #     inputs_embeds=image_features,
        #     attention_mask=attention_mask,
        #     pad_token_id = self.config.pad_token_id,
        #     max_new_tokens=100
        # )
        generated_ids = self.language_model.generate(
            inputs_embeds=image_features,
            attention_mask=attention_mask,
            max_new_tokens=50, 
            do_sample=True,
            num_beams=5,
            temperature=0.7, 
            top_p=0.9, 
            use_cache=True,
            repetition_penalty=1.1,
            pad_token_id = self.config.pad_token_id,
        )
        return generated_ids