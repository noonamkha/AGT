import os

os.environ["HF_HUB_OFFLINE"] = "1" 
os.environ['HF_EVALUATE_OFFLINE'] = '1'
os.environ["HF_DATASETS_OFFLINE"] = "1" 
os.environ["TRANSFORMERS_OFFLINE"] = "1" 
os.environ["DIFFUSERS_OFFLINE"] = "1" 

print("start importing transformers")
from transformers import AutoProcessor, AutoModelForVision2Seq, DeepseekVLHybridForConditionalGeneration

from datasets import load_dataset
print("start importing evaluate")
import evaluate
import torch
from peft import PeftConfig, PeftModel
from torch.utils.data import DataLoader, Dataset, Subset
from data.dataclass import ImageCaptioningDataset
print("done importing everything")

BATCH_SIZE=2
DEVICE="auto"
@torch.no_grad()
def run_eval(
    lora_path=None,
    model_name="deepseek-zero"
):
    # 1. Load your model and processor
    print(f"model_name {model_name} | lora_path {lora_path}")
    model = DeepseekVLHybridForConditionalGeneration.from_pretrained(
        "deepseek-community/deepseek-vl-7b-chat",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa"
    )
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path)
    processor = AutoProcessor.from_pretrained("deepseek-community/deepseek-vl-7b-chat")
    model.eval()

    # 2. Load COCO validation dataset
    test_dataset = ImageCaptioningDataset("test", processor=processor)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    # 3. Load evaluation metrics
    print("start importing metrics")
    bleu = evaluate.load("bleu")
    meteor = evaluate.load("meteor")
    rouge = evaluate.load("rouge")
    print("done importing metrics")
    # cider = evaluate.load("cider")
    # 4. Evaluate on a subset (for speed, e.g., 100 samples)
    predictions = []
    references = []

    for idx, (batch, info) in enumerate(test_loader):
        batch = {k: v.to(device=model.device, dtype=torch.bfloat16 if v.dtype == torch.float32 else v.dtype) for k, v in batch.items()}
        outputs = model.generate(**batch, max_new_tokens=128, pad_token_id=processor.tokenizer.eos_token_id, eos_token_id=processor.tokenizer.eos_token_id)
        outputs_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(batch['input_ids'], outputs)
        ]
        caption = processor.batch_decode(outputs_trimmed, skip_special_tokens=True)
        predictions.extend(caption)
        references.extend(info['caption'])

        # 5. Compute metrics
        if (idx + 1) % 10 == 0:
            print(f"Finish {idx} / {len(test_loader)}")
            array_result = [f"{pred} | {ref}" for pred, ref in zip(predictions[-10:], references[-10:])]
            txt_result = "\n".join(array_result)
            txt_result = f"{txt_result}\n"
            with open(f"/hpcfs/users/a1956473/projects/mm_difs/results/eval_{model_name}.txt", "a") as file:
                file.write(txt_result)
        if (idx + 1) % 100 == 0:
            bleu_result = bleu.compute(predictions=predictions, references=references)
            meteor_result = meteor.compute(predictions=predictions, references=references)
            rouge_result = rouge.compute(predictions=predictions, references=references)
            # cider_result = cider.compute(predictions=predictions, references=references)

            # 6. Print results
            print(f"BLEU: {bleu_result} | METEOR: {meteor_result} | ROUGE: {rouge_result}")

            

    print("final evaluation")
    bleu_result = bleu.compute(predictions=predictions, references=references)
    meteor_result = meteor.compute(predictions=predictions, references=references)
    rouge_result = rouge.compute(predictions=predictions, references=references)
    print(f"BLEU: {bleu_result} | METEOR: {meteor_result} | ROUGE: {rouge_result}")
    # print("CIDEr:", cider_result)
