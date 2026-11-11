import os

import torch
from datasets import load_dataset
from fire import Fire

from data.data_handle import longest_caption
from func.random_seed import fix_seed
from hyperparam import FOLDER_DIFF, HF_NAMESPACE, NUM_DIFF_IMAGES, gen_dir_name


def load_pipe(model_id, device_map="balanced"):
    from diffusers import AutoPipelineForText2Image, FluxPipeline
    if "FLUX" in model_id or "flux" in model_id:
        pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map=device_map)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16, variant="fp16")
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def gen_image(
    dataset="flickr30k-karpathy",
    split="train",
    start_index=0,
    end_index=None,
    num_images=NUM_DIFF_IMAGES,
    num_inference_steps=4,
    guidance_scale=10.0,
    height=768,
    width=768,
    model_id="black-forest-labs/FLUX.1-schnell",
    out_dir=None,
    seed=42,
):
    fix_seed(seed)
    data = load_dataset(f"{HF_NAMESPACE}/{dataset}", split=split).remove_columns("image")
    end_index = len(data) if end_index is None else min(int(end_index), len(data))
    img_folder = out_dir or os.path.join(FOLDER_DIFF, gen_dir_name(dataset))
    os.makedirs(img_folder, exist_ok=True)

    pipe = load_pipe(model_id)
    print(f"{model_id} loaded | {dataset}/{split} [{start_index}:{end_index}] -> {img_folder} | K={num_images}")
    for sam_idx in range(start_index, end_index):
        item = data[sam_idx]
        image_id = str(item['image_id'])
        if all(os.path.exists(os.path.join(img_folder, f"{image_id}_{i}.jpg")) for i in range(num_images)):
            continue
        prompt = longest_caption(item['captions'])
        images = pipe(
            prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images,
            generator=torch.Generator("cuda").manual_seed(seed + sam_idx),
        ).images
        for i, img in enumerate(images):
            path = os.path.join(img_folder, f"{image_id}_{i}.jpg")
            img.save(path + ".tmp", format="JPEG", quality=95)
            os.replace(path + ".tmp", path)
        print(f"Finish {sam_idx}/{end_index} | image_id: {image_id} | caption: {prompt}")


@torch.no_grad()
def gen_flux(prompt="An angry bird is standing in front of the camera.", out="flux-schnell.png"):
    pipe = load_pipe("black-forest-labs/FLUX.1-schnell")
    image = pipe(prompt, num_inference_steps=4, max_sequence_length=256,
                 generator=torch.Generator("cuda").manual_seed(42)).images[0]
    image.save(out)


if __name__ == "__main__":
    Fire({"gen_image": gen_image, "gen_flux": gen_flux})
