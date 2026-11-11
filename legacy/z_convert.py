import json

if __name__ == "__main__":
    file_name = "llava_ft"
    with open(f"/home/nam/projects/vlm-diff/results/{file_name}.json", "r") as file:
        data = json.load(file)
    data = [{
        "image_id": int(item['image_id']),
        'caption': item['caption']
    } for item in data]
    with open(f"{file_name}.json", "w") as f:
        json.dump(data, f, indent=4)