"""
Offline export script for symptoms checker project.
Converts the trained models into files the web page can run on the phone
without a server, and writes them to frontend_examples/offline/.

Usage:
    python export_offline.py           # export text and image models
    python export_offline.py --text    # text model only (no extra libraries needed)
    python export_offline.py --image   # image model only (needs onnx and onnxscript)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib

from symptom_extractor import SymptomExtractor

OUTPUT_DIR = Path("frontend_examples") / "offline"


def _load_json(path: Path) -> Any:
    """
    Load a JSON file.
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _export_tree(tree, classes) -> Dict[str, Any]:
    """
    Convert one decision tree into plain arrays.

    Args:
        tree: A fitted sklearn DecisionTreeClassifier
        classes: Disease index for each of the tree's output columns

    Returns:
        Dictionary with feature, threshold, left/right child and leaf values per node
    """
    t = tree.tree_
    leaf_values = []

    for node in range(t.node_count):
        if t.children_left[node] != -1:
            leaf_values.append(None)
            continue

        # Class proportions at this leaf, stored sparsely as [disease_index, probability]
        counts = t.value[node][0]
        total = counts.sum()
        leaf_values.append([
            [int(classes[i]), round(float(c / total), 6)]
            for i, c in enumerate(counts) if c > 0
        ])

    return {
        "feature": t.feature.tolist(),
        "threshold": [round(float(x), 6) for x in t.threshold],
        "left": t.children_left.tolist(),
        "right": t.children_right.tolist(),
        "value": leaf_values
    }


def export_text_model(artifacts_dir: Path = Path("artifacts")) -> None:
    """
    Export the random forest, the rule-based scorer data and the symptom
    extractor's phrase lists to text_model.json.
    """
    print("Exporting text model...")

    model_data = joblib.load(artifacts_dir / "model.joblib")
    model = model_data["model"]
    meta = _load_json(artifacts_dir / "meta.json")
    extractor = SymptomExtractor(str(artifacts_dir / "symptom_vocab.json"))

    export = {
        "vocab": meta["vocab"],
        "diseases": meta["diseases"],
        "threshold": meta.get("threshold", 0.3),
        "severity_thresholds": meta.get("severity_thresholds", {
            "low": 0.0, "medium": 0.3, "high": 0.6, "critical": 0.8
        }),
        # Symptom extractor
        "match_phrases": extractor.match_phrases,
        "symptom_phrases": extractor.symptom_phrases,
        "fuzzy_threshold": extractor.fuzzy_threshold,
        # Rule-based scorer and result details
        "disease_symptom_map": _load_json(artifacts_dir / "disease_symptom_map.json"),
        "symptom_severity": _load_json(artifacts_dir / "symptom_severity.json"),
        "disease_precautions": _load_json(artifacts_dir / "disease_precaution_map.json"),
        "symptom_descriptions": _load_json(artifacts_dir / "symptom_description.json"),
        # Random forest
        "trees": [_export_tree(tree, model.classes_) for tree in model.estimators_]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "text_model.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(export, f, separators=(',', ':'), ensure_ascii=False)

    print(f"✓ Saved {output_path} ({output_path.stat().st_size / 1e6:.1f} MB, {len(export['trees'])} trees)")


def export_image_model(artifacts_dir: Path = Path("artifacts")) -> None:
    """
    Export the image model to ONNX (image_model.onnx) plus its classes,
    causes and precautions (image_model.json).
    """
    import torch
    from image_model import ImageDiseasePredictor, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

    print("Exporting image model...")

    predictor = ImageDiseasePredictor(str(artifacts_dir))
    predictor.load_model()
    model = predictor.model.cpu().eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUTPUT_DIR / "image_model.onnx"

    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["image"], output_names=["logits"],
        external_data=False
    )
    print(f"✓ Saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    precautions = _load_json(artifacts_dir / "disease_precaution_map.json")
    classes = []
    for class_name in predictor.classes:
        info = predictor.class_info.get(class_name, {})
        disease = info.get("disease", class_name)
        classes.append({
            "class_name": class_name,
            "disease": disease,
            "cause": info.get("cause"),
            "precautions": precautions.get(info.get("precautions_from") or disease.lower(), [])
        })

    info_path = OUTPUT_DIR / "image_model.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump({
            "image_size": IMAGE_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "classes": classes
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved {info_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export models for offline use on the phone")
    parser.add_argument("--text", action="store_true", help="Export only the text model")
    parser.add_argument("--image", action="store_true", help="Export only the image model")
    args = parser.parse_args()

    export_all = not args.text and not args.image
    if args.text or export_all:
        export_text_model()
    if args.image or export_all:
        export_image_model()

    print("\n✓ Offline export completed successfully!")
