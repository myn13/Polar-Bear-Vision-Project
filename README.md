# Polar Bear Vision Project

CS 117 (Computer Vision), Team 9.

## 1. Summary

We re-identify 13 polar bears from short videos (PolarBearVidID) by averaging frozen MegaDescriptor-S-224 frame embeddings (mean pooling) and matching each video to its most similar training video by cosine similarity. We tested whether learned temporal self-attention, trained with cross-entropy or ArcFace, beats this baseline: on the 215 test videos, mean pooling reaches 90.23% Rank-1 accuracy, self-attention 87.44% and self-attention + ArcFace 87.91% (the best-validation seed of each). Learned attention did not beat mean pooling; the largest gains came from better features, not from choosing frames.

## 2. Code map

```
Polar-Bear-Vision-Project/
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── src/
│   ├── core/                       main pipeline
│   │   ├── preprocess.py           frames → splits + embeddings
│   │   ├── extract_large_embeddings.py  the same frames through MegaDescriptor-L-384 (optional, GPU)
│   │   ├── core_objective.py       baseline: video embeddings, Rank-1, comparison chart
│   │   ├── learned_attention.py    self-attention model (the original, Cindy's)
│   │   ├── weights_only_attention.py  self-attention without the value layer (Presentation slide 11)
│   │   ├── value_pooling.py        average pooling + a learned value layer (Presentation slide 11)
│   │   ├── arcface.py              ArcFace loss: optional training loss for self-attention
│   │   ├── train_attention.py      trains a model, saves its weights
│   │   ├── tune_attention.py       chooses ArcFace's s and m on held-out training videos
│   │   ├── evaluate_attention.py   mean pooling vs the trained models on validation
│   │   ├── evaluate_test.py        best self-attention seed vs mean pooling on test
│   │   └── logging_utils.py        colored console logger used by the scripts
│   ├── experiments/                analyses of the baseline
│   │   ├── heatmaps.py             per-frame matching (and which parts of each frame made a match)
│   │   ├── background_test.py      bear vs background: does the model use the enclosure?
│   │   ├── layerwise.py            video embeddings and same- vs other-camera similarities
│   │   ├── zoo_analysis.py         do the mistakes land on zoo-mates?
│   │   ├── compute_numbers.py      validation and test Rank-1 of every trained model, effective frames
│   │   ├── frame_removal_experiment.py  removing the highest- vs lowest-weighted frames
│   │   ├── results_for_presentation.py  the figures on the presentation's result slides
│   │   ├── dataset_stats.py        dataset numbers: bears, zoos, videos, frames, split
│   │   ├── nearest_match_example.py  the closest training videos to one validation video
│   │   └── frame_count.py          mean pooling with fewer frames per video
│   ├── notebooks/
│   │   ├── preprocess_and_make_comparison.ipynb   runs preprocess + baseline
│   │   ├── data_understanding.ipynb               explores the splits and embeddings
│   │   ├── plotting_results.ipynb                 result plots, including the t-SNE (Presentation slide 14)
│   │   └── experiments/                           one notebook per analysis in src/experiments/
├── data/
│   ├── PolarBearVidID/     the dataset (you download it; gitignored)
│   ├── splits/             train.csv, validation.csv, test.csv (one row per sampled frame)
│   └── polarbear_embeddings.npz   28,620 × 768 embeddings + labels
├── models/                 trained weights, models/L384/ for the large backbone (gitignored)
├── results/                saved outputs behind every reported result
├── third_party/            borrowed code, unchanged copies (what we changed: section 3)
│   ├── megadescriptor_s224.py       MegaDescriptor-S-224 model card example
│   ├── megadescriptor_l384.py       MegaDescriptor-L-384 model card example
│   └── learned_attention.py         temporal attention tutorial
└── assets/                 images shown in the notebooks (MegaDescriptor paper, Table 5)
```

## 3. Borrowed code, models, and data.

- **Dataset:** PolarBearVidID on Zenodo — https://zenodo.org/records/7564529 (Paper: Zuerl et al., *Animals* 13(5), 2023, https://doi.org/10.3390/ani13050801). Used as the video re-identification dataset of 1,431 sequences across 13 polar bears.
- **Pretrained Models:**
  - `BVRA/MegaDescriptor-S-224` — https://huggingface.co/BVRA/MegaDescriptor-S-224 (used as our primary frozen feature extractor).
  - `BVRA/MegaDescriptor-L-384` — https://huggingface.co/BVRA/MegaDescriptor-L-384 (used to extract higher-capacity comparison embeddings).
- **Library & Tutorials:**
  - `timm` (`pytorch-image-models`) — https://github.com/huggingface/pytorch-image-models (used to load the Hugging Face MegaDescriptor backbones).
  - Temporal Attention Tutorial — https://medium.com/biased-algorithms/temporal-attention-for-video-understanding-ca6fa7c09409 (referenced for temporal attention design).
- **Borrowed code (unchanged copies in `third_party/`) and the files that changed it:**
  - `third_party/megadescriptor_s224.py` → `load_feature_extractor` in `src/core/preprocess.py`: wrapped in a function, model moved to the device and frozen, resized to exactly 224 × 224 (the card resizes only the short side to 224), no example image.
  - `third_party/megadescriptor_l384.py` → `load_large_extractor` in `src/core/extract_large_embeddings.py`: the same changes; the 384 × 384 resize is unchanged.
  - `third_party/learned_attention.py` → `src/core/learned_attention.py`: the scale is a number instead of a CPU tensor (runs on a GPU), `VideoClassificationModel` is renamed `VideoReIDModel` and returns the video embedding instead of the attention weights, and the random example data and training loop are removed (training is in `src/core/train_attention.py`).
- **Forks:** none. All other code in `src/` was written by our team.
- **AI Tool Assistance:** Used AI assistance (Gemini / Claude) to help draft and debug helper functions, experiment scripts, and documentation, and ChatGPT for slide preparation.

## 4. Setup and experiments

### Setup

1. **Python environment.** The pipeline was last run with Python 3.13.

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Dataset (only needed to rerun preprocessing).** Download `PolarBearVidID.zip` (1.6 GB) from Zenodo (link below) and unzip it into `data/PolarBearVidID/`, so the images are at `data/PolarBearVidID/000/000C01T000F000.jpg` and so on. The zip has no top-level folder (it contains `000/`, `001/`, ... directly), so create `data/PolarBearVidID/` first and unzip into it.

3. **Trained weights and L-384 embeddings (only needed to rerun the trained-model results).** Download them from Google Drive: https://drive.google.com/drive/folders/1jL_ygEsEwQ_Scr9zLEIoHD-070TPRBFM?usp=sharing (about 700 MB in total) and keep the folder layout:

   | Files | Size | Put them in | Needed for |
   |---|---|---|---|
   | `temporal_attention_seed0–4.pt` | 5 × 7 MB | `models/` | self-attention (Presentation slides 7–14, Video slides 7–8) |
   | `temporal_attention_arcface_s16_m0.5_seed0–4.pt` | 5 × 7 MB | `models/` | self-attention + ArcFace (Presentation slides 7–8, Video slide 7) |
   | `weights_only_attention_seed0–4.pt`, `value_pooling_seed0–4.pt` | 5 × 5 MB, 5 × 2 MB | `models/` | frame weights only, value layer only (Presentation slide 11) |
   | the same 20 files for MegaDescriptor-L-384 | 427 MB | `models/L384/` | Presentation slides 9–11 |
   | `polarbear_embeddings_L384.npz` | 163 MB | `data/` | Presentation slides 9–11, Video slide 8 |

### Experiments

| Goal | What to run | Needs dataset? | Time |
|---|---|---|---|
| Explore the data (counts, splits, leakage check, embeddings) | `src/notebooks/data_understanding.ipynb` | yes | about 24 min on a laptop CPU, faster with a GPU |
| Run the baseline and make the comparison chart | `src/notebooks/preprocess_and_make_comparison.ipynb` | no | seconds |
| Extract MegaDescriptor-L-384 embeddings (writes `data/polarbear_embeddings_L384.npz`, required for `L384` training and the `src/experiments/` result scripts) | `python -m src.core.extract_large_embeddings` | yes | about 55 min on an RTX 2060 |
| Choose ArcFace's s and m on held-out training videos (validation untouched) | `python -m src.core.tune_attention`, then train with the printed command | no | about 35 min on a laptop CPU |
| Train models for seeds `0–4` (note: `--model self_attention` saves `temporal_attention_seed<N>.pt`; `weights_only_attention` and `value_pooling` use their own names) | `for s in 0 1 2 3 4; do python -m src.core.train_attention --model self_attention --seed $s; done` (repeat with `--model weights_only_attention` / `--model value_pooling`; add `--loss arcface --arcface-scale 16 --arcface-margin 0.5` for ArcFace; for `L384`, add `--embeddings data/polarbear_embeddings_L384.npz --out models/L384/<prefix>_seed${s}.pt` where `<prefix>` is `temporal_attention`, `weights_only_attention`, or `value_pooling`; add `--device cuda` for a GPU) | no (`L384` needs `polarbear_embeddings_L384.npz`) | ~15–50s per seed on a laptop CPU |
| Compare mean pooling and self-attention on validation (writes `results/attention_comparison_runs.csv`) | `python -m src.core.evaluate_attention` (plain self-attention, seeds 0–4; `src/core/evaluate_test.py` and `src/notebooks/plotting_results.ipynb` pick the best seed from this). For every trained model: add `--weights "models/*_seed*.pt" --out results/validation_comparison.csv` | no | seconds |
| Test accuracy of the best-validation self-attention and self-attention + ArcFace seeds vs mean pooling (writes `results/test_attention_comparison.csv`; requires `evaluate_attention`; the bar chart is drawn by `src/notebooks/plotting_results.ipynb`) | `python -m src.core.evaluate_test` | no | seconds |
| t-SNE (Presentation slide 14) and other result plots (requires `evaluate_attention` and `evaluate_test` outputs) | `src/notebooks/plotting_results.ipynb` | no | about a minute |
| Validation and test Rank-1 of every trained model, effective frames (writes `results/val_test_runs.csv`; requires `L384` embeddings + trained `models/` and `models/L384/` checkpoints) | `python -m src.experiments.compute_numbers` | no (needs `L384` embeddings) | ~1 min |
| Removing the highest- vs lowest-weighted frames (requires `L384` embeddings + `temporal_attention_seed{0..4}.pt` in `models/` and `models/L384/`) | `python -m src.experiments.frame_removal_experiment` | no (needs `L384` embeddings) | ~1–2 min |
| Dataset numbers: bears, zoos, videos, frames, split (writes `results/dataset_stats.csv`) | `python -m src.experiments.dataset_stats` | yes | seconds |
| Closest training videos to one validation video (writes `results/nearest_match_example.csv`) | `python -m src.experiments.nearest_match_example` | no | seconds |
| Mean pooling with 1–20 frames per video, validation (writes `results/frame_count.csv`) | `python -m src.experiments.frame_count` | no | ~10 sec |


Run the commands from the repo folder. If `data/splits/*.csv` and `data/polarbear_embeddings.npz` already exist, `run_pipeline` skips preprocessing entirely, so **Run All** works without the dataset. To regenerate them, put the dataset in `data/PolarBearVidID/` and call `preprocess.run_pipeline(..., overwrite=True)`.

## 5. Results. 

**Summary of results**
| Result | Produced by | Saved output | Status |
|---|---|---|---|
| Presentation slide 4: Baseline Rank-1 vs. 29 wildlife datasets (test 90.23%; average of the other 29: 69.1%) | `src/notebooks/preprocess_and_make_comparison.ipynb`, section "Test version (presentation slide 4)" | `results/baseline_rank1_vs_29_wildlife_datasets_test.png`, `results/core_comparison_table_test.csv` (validation version: the same names without `_test`) | Done |
| Presentation slides 7, 8, 9, 11: validation & test Rank-1, effective frames | `python -m src.experiments.compute_numbers` | `results/val_test_runs.csv` | Done |
| Presentation slide 10, Video slide 8: removing highest- vs. lowest-weighted frames | `python -m src.experiments.frame_removal_experiment` | `results/frame_removal_runs.csv` | Done |
| Presentation slide 14: t-SNE Video Embeddings | `src/notebooks/plotting_results.ipynb`, cell 15 (t-SNE) | `results/tsne_video_embeddings.png` | Done |
| Presentation slide 8: Slide Results 1: test Rank-1 of every seed, S-224 | `python -m src.experiments.results_for_presentation` | `results/seed_results.png` | Done |
| Presentation slide 9: Slide Results 2: larger backbone, S-224 vs. L-384 | `python -m src.experiments.results_for_presentation` | `results/larger_backbone.png` | Done |
| Presentation slide 10: Slide Results 3: effect of removing weighted frames | `python -m src.experiments.results_for_presentation` | `results/frame_weight_effect.png` | Done |
| Presentation slide 11: Slide Results 4: exploratory, frame weights vs. value layer | `python -m src.experiments.results_for_presentation` | `results/final_improvement.png` | Done |
| Presentation slide 12: Slide Examples that failed (1) | `src/notebooks/experiments/attention_heatmaps.ipynb`, section "6. Make all the figures" | `results/failure_009C02T069.png` (8 of the 20 frames the notebook draws) | Done |
| Presentation slide 13: Slide Examples that failed (2) | `src/notebooks/experiments/attention_heatmaps.ipynb`, section "6. Make all the figures" | `results/failure_002C02T074.png` (8 of the 20 frames the notebook draws) | Done |
| Presentation slide 3, Video slide 3: dataset statistics (13 bears, 6 zoos, 1,431 videos, 138,363 frames, 28,620 sampled frames, split 1,001 / 215 / 215) | `python -m src.experiments.dataset_stats` | `results/dataset_stats.csv` | Done |
| Presentation slide 7, Video slide 7: test Rank-1 of mean pooling, self-attention and self-attention + ArcFace (90.23% / 87.44% / 87.91%) | `python -m src.core.evaluate_test`, then `src/notebooks/plotting_results.ipynb`, cell 1 (chart) | `results/test_attention_comparison.csv`, `results/test_attention_comparison.png` | Done |
| Video slide 4: example match (validation video 000C01T004 → training video 000C01T019, cosine 0.951) | `python -m src.experiments.nearest_match_example` | `results/nearest_match_example.csv` | Done |
| Video slide 8: background only, bear hidden (72% on validation) | `src/notebooks/experiments/background_check.ipynb`, section "Accuracy of each version (video slide 8)" | `results/background/accuracy.csv`, `results/background/accuracy.png` (72.09%) | Done |
| Video slide 9: mean pooling with 4 / 8 / 20 frames per video (85.58% / 86.98% / 88.84% on validation) | `python -m src.experiments.frame_count` | `results/frame_count.csv` | Done |

The script behind each table and figure is listed in [Experiments](#experiments).

**Main result: learned self-attention is not reliably better than average pooling.** Rank-1 accuracy (%) on the 215 validation and 215 test videos. Trained models are the average of 5 seeds, with the lowest and highest seed in parentheses. *Frames used* is the effective number of frames the model relies on, out of 20.

| Backbone | Method | Frames used | Validation | Test |
|---|---|---|---|---|
| MegaDescriptor-S-224 | Average pooling | 20 | 88.84 | 90.23 |
| | Self-attention | 4.6 | 84.93 (82.3–87.0) | 87.72 (86.0–89.8) |
| | Self-attention + ArcFace | 8.9 | 89.02 (87.0–90.7) | 90.33 (87.9–93.0) |
| MegaDescriptor-L-384 | Average pooling | 20 | 90.70 | 92.56 |
| | Self-attention | 4.0 | 91.91 (91.6–92.6) | 91.44 (88.8–93.0) |
| | Self-attention + ArcFace | 10.1 | 91.35 (89.3–92.6) | 92.37 (91.2–94.0) |

## References
- **Model paper:** Čermák et al., "WildlifeDatasets: An open-source toolkit for animal re-identification", WACV 2024. https://arxiv.org/abs/2311.09118 ([PDF](https://arxiv.org/pdf/2311.09118); results by model size are in Table 5)
- **Backbone paper:** Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021. https://arxiv.org/abs/2103.14030
- **ArcFace loss:** Deng, Guo, Xue & Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019. https://arxiv.org/abs/1801.07698
