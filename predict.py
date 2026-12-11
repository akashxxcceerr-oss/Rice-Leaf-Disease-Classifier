#!/usr/bin/env python3
"""CLI tool for single-image rice leaf disease inference."""
from __future__ import annotations

import argparse
import json
import pathlib

from inference import DEFAULT_MODEL_PATH, RiceLeafClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a rice leaf image.")
    parser.add_argument("image", type=pathlib.Path, help="Path to input image (JPG/PNG).")
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to .tflite or .keras model (default: {DEFAULT_MODEL_PATH.name}).",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON.")
    args = parser.parse_args()

    clf = RiceLeafClassifier(model_path=args.model)
    result = clf.predict_file(args.image)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Predicted : {result['predicted_class']} ({result['confidence']:.2%})")
        print(f"Latency   : {result['inference_ms']} ms")
        for cls, prob in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
            print(f"  {cls:10s}: {prob:.4f}")


if __name__ == "__main__":
    main()
