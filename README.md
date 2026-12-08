# Polar Bear Vision Project

CS 117 (Computer Vision), Team 9.

## 1. Summary

We re-identify individual polar bears from short video clips across 13 known bears using MegaDescriptor-S-224 frame embeddings matched via cosine similarity against training videos. To test whether learned temporal aggregation outperforms simple averaging, we compare uniform 20-frame mean pooling against a learned self-attention pooling model evaluated over 5 random seeds on 215 validation and 215 test videos. Our main finding is that learned self-attention is not reliably better than mean pooling, showing that selective frame weighting does not consistently beat uniform averaging across runs.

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
│   │   ├── weights_only_attention.py  self-attention without the value layer (report, Table 3)
│   │   ├── value_pooling.py        average pooling + a learned value layer (report, Table 3)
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
│   │   └── results_for_presentation.py  the figures on the presentation's result slides
│   ├── notebooks/
│   │   ├── preprocess_and_make_comparison.ipynb   runs preprocess + baseline
│   │   ├── data_understanding.ipynb               explores the splits and embeddings
│   │   ├── plotting_results.ipynb                 result plots, including the report's t-SNE (Figure 2)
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
- **AI Tool Assistance:** Used AI assistance (Gemini / Claude) to help draft and debug helper functions, experiment scripts, and documentation.

## 4. Setup and experiments

### Setup

1. **Python environment.** The pipeline was last run with Python 3.13.

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt

2. **Dataset (only needed to rerun preprocessing).** Download `PolarBearVidID.zip` (1.6 GB) from Zenodo (link below) and unzip it into `data/PolarBearVidID/`, so the images are at `data/PolarBearVidID/000/000C01T000F000.jpg` and so on. The zip has no top-level folder (it contains `000/`, `001/`, ... directly), so create `data/PolarBearVidID/` first and unzip into it.

### Experiments

| Goal | What to run | Needs dataset? | Time |
|---|---|---|---|
| Explore the data (counts, splits, leakage check, embeddings) | `src/notebooks/data_understanding.ipynb` | yes | about 24 min on a laptop CPU, faster with a GPU |
| Run the baseline and make the comparison chart | `src/notebooks/preprocess_and_make_comparison.ipynb` | no | seconds |
| Extract MegaDescriptor-L-384 embeddings (writes `data/polarbear_embeddings_L384.npz`, required for `L384` training and the `src/experiments/` result scripts) | `python -m src.core.extract_large_embeddings` | yes | about 55 min on an RTX 2060 |
| Choose ArcFace's s and m on held-out training videos (validation untouched) | `python -m src.core.tune_attention`, then train with the printed command | no | about 35 min on a laptop CPU |
| Train models for seeds `0–4` (note: `--model self_attention` saves `temporal_attention_seed<N>.pt`; `weights_only_attention` and `value_pooling` use their own names) | `for s in 0 1 2 3 4; do python -m src.core.train_attention --model self_attention --seed $s; done` (repeat with `--model weights_only_attention` / `--model value_pooling`; add `--loss arcface --arcface-scale 16 --arcface-margin 0.5` for ArcFace; for `L384`, add `--embeddings data/polarbear_embeddings_L384.npz --out models/L384/<prefix>_seed${s}.pt` where `<prefix>` is `temporal_attention`, `weights_only_attention`, or `value_pooling`; add `--device cuda` for a GPU) | no (`L384` needs `polarbear_embeddings_L384.npz`) | ~15–50s per seed on a laptop CPU |
| Compare mean pooling and self-attention on validation (writes `results/attention_comparison_runs.csv`) | `python -m src.core.evaluate_attention` (plain self-attention, seeds 0–4; `src/core/evaluate_test.py` and `src/notebooks/plotting_results.ipynb` pick the best seed from this). For every trained model: add `--weights "models/*_seed*.pt" --out results/validation_comparison.csv` | no | seconds |
| Test accuracy of the best self-attention seed vs mean pooling (writes `results/test_attention_comparison.csv`; requires `evaluate_attention`) | `python -m src.core.evaluate_test` | no | seconds |
| Report Figure 2 (t-SNE) and other result plots (requires `evaluate_attention` and `evaluate_test` outputs) | `src/notebooks/plotting_results.ipynb` | no | about a minute |
| Validation and test Rank-1 of every trained model, effective frames, zoo-mate counts (writes `results/val_test_runs.csv`; requires `L384` embeddings + trained `models/` and `models/L384/` checkpoints) | `python -m src.experiments.compute_numbers` | no (needs `L384` embeddings) | ~1 min |
| Report Table 2: removing the highest- vs lowest-weighted frames (requires `L384` embeddings + `temporal_attention_seed{0..4}.pt` in `models/` and `models/L384/`) | `python -m src.experiments.frame_removal_experiment` | no (needs `L384` embeddings) | ~1–2 min |


Run the commands from the repo folder. If `data/splits/*.csv` and `data/polarbear_embeddings.npz` already exist, `run_pipeline` skips preprocessing entirely, so **Run All** works without the dataset. To regenerate them, put the dataset in `data/PolarBearVidID/` and call `preprocess.run_pipeline(..., overwrite=True)`.

## 5. Results. 

**Summary of results**
| Result | Produced by | Saved output | Status |
|---|---|---|---|
| Presentation slide 4: Baseline Rank-1 vs. 29 wildlife datasets | `src/notebooks/preprocess_and_make_comparison.ipynb` | `results/baseline_rank1_vs_29_wildlife_datasets.png`, `results/core_comparison_table.csv` | Not done (saved chart is the validation version, 88.84%; the slide shows test 90.23% and the 69.1% average) |
| Presentation slides 7, 8, 9, 11: Report Table 1 (validation & test Rank-1, effective frames, zoo-mate counts) | `src/experiments/compute_numbers.py` | `results/val_test_runs.csv` | Done |
| Presentation slide 10, Video slide 8: Report Table 2 (removing highest- vs. lowest-weighted frames) | `src/experiments/frame_removal_experiment.py` | `results/frame_removal_runs.csv` | Not done (saved file shows 84.74% vs. 84.42%; the slides show 84.56% vs. 84.59%) |
| Presentation slide 14: Report Figure 2 (t-SNE Video Embeddings) | `src/notebooks/plotting_results.ipynb` | `results/tsne_video_embeddings.png` | Done |
| Presentation slide 8: Slide Results 1: test Rank-1 of every seed, S-224 | `python -m src.experiments.results_for_presentation` | `results/seed_results.png` | Done |
| Presentation slide 9: Slide Results 2: larger backbone, S-224 vs. L-384 | `python -m src.experiments.results_for_presentation` | `results/larger_backbone.png` | Done |
| Presentation slide 10: Slide Results 3: effect of removing weighted frames | `python -m src.experiments.results_for_presentation` | `results/frame_weight_effect.png` | Not done (same as Report Table 2) |
| Presentation slide 11: Slide Results 4: ablation, frame weights vs. value layer | `python -m src.experiments.results_for_presentation` | `results/final_improvement.png` | Done |
| Presentation slide 12: Slide Examples that failed (1) | src/notebooks/experiments/attention_heatmaps.ipynb | results/failure_009C02T069.png | Done |
| Presentation slide 13: Slide Examples that failed (2) | src/notebooks/experiments/attention_heatmaps.ipynb | results/failure_002C02T074.png | Done |
| Presentation slide 3, Video slide 3: dataset statistics (13 bears, 6 zoos, 1,431 videos, 138,363 frames, 28,620 sampled frames, split 1,001 / 215 / 215) | `python -m src.experiments.dataset_stats` | `results/dataset_stats.csv` | Not done |
| Presentation slide 7, Video slide 7: test Rank-1 of mean pooling, self-attention and self-attention + ArcFace (90.23% / 87.44% / 87.91%) | `python -m src.core.evaluate_test` | `results/test_attention_comparison.csv`, `results/test_attention_comparison.png` | Not done (saved chart has 2 bars, seed 0: 86.98%) |
| Video slide 4: example match (validation video 000C01T004 → training video 000C01T019, cosine 0.951) | `python -m src.experiments.nearest_match_example` | `results/nearest_match_example.csv` | Not done |
| Video slide 8: background only, bear hidden (72% on validation) | `src/notebooks/experiments/background_check.ipynb` | `results/background/accuracy.csv` | Not done (no saved output) |
| Video slide 9: mean pooling with 4 / 8 / 20 frames per video (85.58% / 86.98% / 88.84% on validation) | `python -m src.experiments.frame_count` | `results/frame_count.csv` | Not done |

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

**What we found**

- **Self-attention relies on only 4–5 of the 20 frames.** Its largest weight takes about half of the total, and all ten plain self-attention models classify the training videos with 100% accuracy, a form of overfitting. ArcFace spreads the weights over about twice as many frames and brings self-attention level with averaging, but not above it.
- **The weights don't mark the frames that matter.** With S-224, removing the 5 highest-weighted frames (85% of the weight) lowers accuracy no more than removing 5 random frames (84.56% vs. 84.59%). A clear difference appears only when half of the frames are removed.
- **The frame weights hurt; the value layer helps.** Testing each part of self-attention on its own, the learned frame weights are worse than averaging in every run, while the learned value layer is better. Average pooling followed by a trained value layer gives our best results (exploratory, planned after seeing the earlier test results):

  | Test Rank-1 (%) | S-224 | L-384 |
  |---|---|---|
  | Average pooling | 90.23 | 92.56 |
  | Self-attention (frame weights + value layer) | 87.72 | 91.44 |
  | Frame weights only, trained alone | 81.77 | 84.84 |
  | **Average pooling + value layer, trained alone** | **93.77** | **93.49** |

- **A better backbone helps more than learning to combine frames.** Switching from S-224 to L-384 raises average pooling by 2.33 points on test.
- **The model partly recognizes the scene, not only the bear.** Bears from the same zoo sit next to each other in the embedding space (11 of 13 bears' closest other bear is a zoo-mate), and 11 of average pooling's 24 validation mistakes are zoo-mates (2.6 expected by chance). With the bear hidden, the background alone identifies 72.09% of validation videos (bear only: 77.67%, full frames: 84.65%, using 5 frames per video). Because the enclosure and camera view are in every frame, averaging already keeps that information.

<img src="results/tsne_video_embeddings.png" alt="t-SNE of the video embeddings of plain self-attention" width="520">

*t-SNE of plain self-attention's video embeddings (S-224, seed 2). Colors are bears; pairs of shades of one hue share a zoo. Produced by running src/notebooks/plotting_results.ipynb*

**Limitations.** The same 13 bears and enclosures appear in training and testing, so accuracy may be higher than for a bear filmed somewhere new. With 215 query videos, differences under about 2 percentage points are within the variation between seeds.


## 6. Method

### Data & Preprocessing (`src/core/preprocess.py`)

PolarBearVidID contains **13 individual polar bears** housed across six zoos, totaling **1,431 video sequences** and **138,363 frames** recorded at 12.5 fps (up to 100 frames per sequence). Filenames encode metadata such as `000C01T038F005.jpg` (bear `000`, camera `C01`, tracklet `T038`, frame `F005`), where everything before `F` defines a unique video sequence (`000C01T038`).

`run_pipeline` executes five steps:
1. Parse bear ID, sequence ID, and frame index from every filename.
2. Sample **20 evenly spaced frames** per sequence (`138,363 → 28,620` frames).
3. Stratify by bear and split **videos** `70 / 15 / 15` into train / validation / test (`1,001 / 215 / 215` videos), keeping all frames of a video in the same split to prevent data leakage.
4. Save split manifests to `data/splits/` (`train.csv`, `validation.csv`, `test.csv`).
5. Extract 768-D embeddings for every sampled frame using frozen `MegaDescriptor-S-224` (Swin-Small, `224 × 224` input) and save them to `data/polarbear_embeddings.npz`.

### Baseline (`src/core/core_objective.py`)

1. Average each video's 20 frame embeddings element-wise into a single video embedding (**mean pooling**).
2. Match each test/validation video to its nearest training video via **cosine similarity** and report **Rank-1 accuracy** (the percentage of query videos whose top-1 match shows the same bear).
3. Benchmark PolarBearVidID Rank-1 accuracy against MegaDescriptor's published scores across 29 other wildlife datasets.

### Learned Temporal Self-Attention & Ablations (`src/core/learned_attention.py`, `src/core/train_attention.py`)

* **Self-Attention (`VideoReIDModel`):** Replaces uniform averaging with pairwise frame self-attention (`20 × 20` attention matrix) followed by a learned value projection and pooling. Trained on training videos only (`Adam`, `lr = 0.001`, `batch_size = 64`, `40` epochs, seeds `0–4`) and evaluated identically via cosine nearest-neighbor matching (`evaluate_attention.py`, `src/experiments/compute_numbers.py`).
* **Training Objectives:** Trained either with standard 13-way **Cross-Entropy** or **ArcFace** (`core/arcface.py`), which L2-normalizes video embeddings and enforces an angular margin ($s = 16$, $m = 0.5$, tuned strictly on held-out training videos in `src/core/tune_attention.py`).
* **Component Ablations:** To isolate which component drives performance, we train frame weights without a value layer (`src/core/weights_only_attention.py`) and a learned value layer after uniform mean pooling (`src/core/value_pooling.py`). All experiments are repeated on `MegaDescriptor-L-384` embeddings (`src/core/extract_large_embeddings.py`).


## 7. Timeline

| Task | Assigned to | Due | Status |
|---|---|---|---|
| Preprocess data | My, Shizuka | Nov 3 | Done |
| Run model on polar bear data and graph results | Kavita, My | Nov 10 | Done |
| Initial group analysis | Everyone | Nov 15 | Done |
| Implement learned attention model | Cindy, Shizuka, Kavita | Nov 15 | Done |

### After Nov 17

| Task | Assigned to | Status |
|---|---|---|
| Preprocess and split data | Kavita, Cindy | Done|
| Train model | Shizuka | Done |
| Test and graph results | Kavita, Cindy | Done |
| Group analysis | Everyone | Done |
| Finalize CONTRIBUTIONS.md | Everyone | Done |
| Finalize README.md | Everyone | Done |
| Run every command from a fresh clone | My | Done |
| Add pinned versions to requirements.txt | Cindy | Done |
| Finalize code map | Everyone | Done |
| Create results section | Everyone | Done |

## References
- **Model paper:** Čermák et al., "WildlifeDatasets: An open-source toolkit for animal re-identification", WACV 2024. https://arxiv.org/abs/2311.09118 ([PDF](https://arxiv.org/pdf/2311.09118); results by model size are in Table 5)
- **Backbone paper:** Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021. https://arxiv.org/abs/2103.14030
- **ArcFace loss:** Deng, Guo, Xue & Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019. https://arxiv.org/abs/1801.07698
- **Same idea for faces in video:** Yang et al., "Neural Aggregation Network for Video Face Recognition", CVPR 2017. https://arxiv.org/abs/1603.05474
- **Same idea for image sets of people:** Liu, Yan & Ouyang, "Quality Aware Network for Set to Set Recognition", CVPR 2017. https://arxiv.org/abs/1704.03373
- **Temporal pooling vs attention in video person re-ID:** Gao & Nevatia, "Revisiting Temporal Modeling for Video-based Person ReID", 2018. https://arxiv.org/abs/1805.02104 (on MARS, temporal attention and average pooling tie at 83.3% rank-1)
