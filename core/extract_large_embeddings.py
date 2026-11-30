"""
Embeddings from the LARGE MegaDescriptor (MegaDescriptor-L-384) for exactly the same 28,620 frames as the
baseline's data/polarbear_embeddings.npz (MegaDescriptor-S-224), in the same order, so every script can
run on either file with --embeddings.

Same steps as core/preprocess.py (frozen model in evaluation mode, resize without keeping the aspect
ratio, normalize to -1..1, its extract_and_save_embeddings function), except the model and its
384 x 384 input. Model card: https://huggingface.co/BVRA/MegaDescriptor-L-384

Run from the repo folder (needs the dataset in data/PolarBearVidID/; a GPU makes it much faster):
    python -m core.extract_large_embeddings
"""

import argparse
import time

import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T

from core.preprocess import extract_and_save_embeddings

MODEL = "hf-hub:BVRA/MegaDescriptor-L-384"
IMAGE_SIZE = 384


def load_large_extractor(device="cpu"):
    """The frozen MegaDescriptor-L-384 and its input transform (as load_feature_extractor in preprocess.py)."""
    model = timm.create_model(MODEL, pretrained=True).to(device).eval()
    model.requires_grad_(False)
    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return model, transform


def main():
    parser = argparse.ArgumentParser(description="Extract MegaDescriptor-L-384 embeddings for the baseline's frames.")
    parser.add_argument("--source", default="data/polarbear_embeddings.npz",
                        help="the S-224 file whose frames (and order) to reuse (default: %(default)s)")
    parser.add_argument("--out", default="data/polarbear_embeddings_L384.npz", help="default: %(default)s")
    parser.add_argument("--batch-size", type=int, default=16, help="default: %(default)s")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="default: %(default)s")
    parser.add_argument("--limit", type=int, default=0, help="only the first N frames (for a speed test)")
    args = parser.parse_args()

    source = np.load(args.source)
    manifest = pd.DataFrame({col: source[col] for col in ["member", "identity", "sequence", "split"]})
    if args.limit:
        manifest = manifest.iloc[:args.limit]

    model, transform = load_large_extractor(args.device)
    config = timm.data.resolve_model_data_config(model)
    print(f"{MODEL}: model card input {config['input_size']}, mean {config['mean']}, std {config['std']}; "
          f"using {IMAGE_SIZE}x{IMAGE_SIZE}, mean/std 0.5 (as preprocess.py)")

    start = time.time()
    extract_and_save_embeddings(manifest, model, transform, args.out, batch_size=args.batch_size, device=args.device)
    seconds = time.time() - start
    print(f"{len(manifest)} frames in {seconds:.0f} s ({len(manifest) / seconds:.1f} frames/s)")


if __name__ == "__main__":
    main()
