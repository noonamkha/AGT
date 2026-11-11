from matplotlib.pylab import False_
import requests
from PIL import Image

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaConfig, LlamaModel, LlamaForCausalLM, LlamaForQuestionAnswering
import time



def run_model(model2, inputs):
    pass
    output = model2(**inputs)
    return output
    

if __name__ == "__main__":

    model_id = "llava-hf/llava-1.5-7b-hf"
    config = LlavaConfig.from_pretrained(model_id, vision_feature_layer=-1)
    model2 = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        config=config,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0"
    )


    processor = AutoProcessor.from_pretrained(model_id, config=config)

    # Define a chat history and use `apply_chat_template` to get correctly formatted prompt
    # Each value in "content" has to be a list of dicts with types ("text", "image") 
    img_url = "000000252219.jpg"
    conversation = [
        {

        "role": "user",
        "content": [
            {"type": "text", "text": "Write a short caption for this image."},
            {"type": "image", "image": img_url},
            ],
        },
    ]
    conversation2 = [
        {

        "role": "user",
        "content": [
            {"type": "text", "text": "Write a short caption for this image."},
            {"type": "image"},
            ],
        },
    ]
    inputs = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt',
                padding="max_length",
                max_length=700,
                truncation=True).to(device="cuda")
    # prompt = processor.apply_chat_template(conversation2, add_generation_prompt=True)

    # raw_image = Image.open(img_url)
    # inputs2 = processor(images=raw_image, text=prompt, return_tensors='pt').to(0, torch.float16)
    
    count0 = 0
    count1 = 0

    # for param in model2.parameters():
    #     count0+=1
    #     param.requires_grad = False

    for name, param in model2.named_parameters():
        if any(s in name for s in ["q_proj"]):
            param.requires_grad = True
        else:
            param.requires_grad = False
    # for param in model2.model2.vision_tower.vision_model.encoder.layers.parameters():
    #     param.requires_grad = True
    # for param in model2.language_model.model2.parameters():
    #     param.requires_grad = True
    trainable = sum(p.numel() for p in model2.parameters() if p.requires_grad)
    non_trainable = sum(p.numel() for n, p in model2.named_parameters())
    print("Trainable params:", sum(p.numel() for p in model2.parameters() if p.requires_grad))
    print("Percent:", trainable/non_trainable)

    labels = processor.tokenizer(
        "heheheh hehehe hahaha", 
        return_tensors="pt",
        add_special_tokens=False,
        padding="max_length",
        max_length=700,
        truncation=True
    )

    optimizer = torch.optim.AdamW(model2.parameters(), lr=0.0001, weight_decay=0.01)
    for i in range(10):
        pass
        # optimizer.zero_grad()
        inputs["labels"] = labels['input_ids'][0].to(device=model2.device)
        output = model2(**inputs)
        # output.loss.backward()
        # optimizer.step()
        # print(f"idx: {i}")
        pass

    model2.eval()
    with torch.no_grad():
        output = model2(**inputs)
        output = model2.generate(**inputs, max_new_tokens=200)
    print(processor.decode(output[0][2:], skip_special_tokens=True))
    pass
