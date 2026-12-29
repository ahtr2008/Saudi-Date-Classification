"""Classify a single date photo using the exported ONNX model."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

def preprocess(image_path, cfg):
    resize = int(cfg["resize_size"])
    crop = int(cfg["img_size"])
    if crop > resize:
        raise ValueError("Crop size exceeds resize size")
    with Image.open(image_path) as src:
        image = src.convert("RGB").resize((resize, resize), Image.Resampling.BILINEAR)
    left = int(round((resize - crop) / 2.0))
    image = image.crop((left, left, left + crop, left + crop))
    arr = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    arr = (arr - np.asarray(cfg["mean"], dtype=np.float32)) / np.asarray(cfg["std"], dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)

def classify(image_path, model_path, metadata_path):
    cfg = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    logits = session.run(["scores"], {"image": preprocess(image_path, cfg)})[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    ranking = np.argsort(probabilities)[::-1]
    names = cfg["class_names"]
    top = [{"variety": names[int(i)], "softmax_score": float(probabilities[int(i)])} for i in ranking[:3]]
    return {"prediction": top[0]["variety"], "softmax_score": top[0]["softmax_score"], "top3": top,
            "note": "Classification is limited to the nine training varieties; scores are not calibrated guarantees."}

def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a photo of one date fruit")
    parser.add_argument("--model", type=Path, default=here / "date_classifier.onnx")
    parser.add_argument("--metadata", type=Path, default=here / "model_metadata.json")
    args = parser.parse_args()
    print(json.dumps(classify(args.image, args.model, args.metadata), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
