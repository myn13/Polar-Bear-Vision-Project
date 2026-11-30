# Polar Bear Vision Project

CS 117 (Computer Vision), Team 9.

We re-identify **individual polar bears from short video clips**: given a clip of a bear, say which of the 13 known bears it is. Each frame is turned into an embedding by a pretrained wildlife re-identification model (**MegaDescriptor-S-224**), the frames of each video are combined into one video embedding, and a test video is identified by finding the most similar training video.

The research question is whether **learning how to combine the frames** (a temporal attention model) beats simply averaging them.

## Setup

1. **Python environment.** The pipeline was last run with Python 3.13.

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Dataset (only needed to rerun preprocessing).** Download `PolarBearVidID.zip` (1.6 GB) from Zenodo (link below) and unzip it into `data/PolarBearVidID/`, so the images are at `data/PolarBearVidID/000/000C01T000F000.jpg` and so on. The zip has no top-level folder (it contains `000/`, `001/`, ... directly), so create `data/PolarBearVidID/` first and unzip into it.

## Data

- **Dataset:** PolarBearVidID on Zenodo: https://zenodo.org/records/7564529
  - Dataset paper: Zuerl et al., "PolarBearVidID: A Video-based Re-Identification Benchmark Dataset for Polar Bears", *Animals* 13(5), 2023. https://doi.org/10.3390/ani13050801
- **Frame embeddings** polarbear_embeddings.npz
- **Model weights:** MegaDescriptor-S-224 on Hugging Face: https://huggingface.co/BVRA/MegaDescriptor-S-224
- **Trained learned attention weights** (5 seeds: `temporal_attention_seed0.pt` to `temporal_attention_seed4.pt`) on Google Drive: https://drive.google.com/drive/folders/1jL_ygEsEwQ_Scr9zLEIoHD-070TPRBFM?usp=sharing. Put them in `models/`, then run `python -m core.evaluate_attention`.

## How to run

| Goal | What to run | Needs dataset? | Time |
|---|---|---|---|
| Explore the data (counts, splits, leakage check, embeddings) | `notebooks/data_understanding.ipynb` | no | seconds |
| Run the baseline and make the comparison chart | section 2 of `notebooks/preprocess_and_make_comparison.ipynb` | no | seconds |
| Regenerate the splits and embeddings | section 1 of `notebooks/preprocess_and_make_comparison.ipynb` | yes | about 24 min on a laptop CPU, faster with a GPU |
| Train a model (saves `models/<model>_seed<N>.pt`) | `python -m core.train_attention --model self_attention --seed 0` (or `--model value_pooling` / `--model weights_only_attention`; add `--loss arcface --arcface-scale 16 --arcface-margin 0.5` for ArcFace; one run per seed, seeds 0-4; add `--device cuda` for a GPU) | no | about 1 min per seed on a laptop CPU |
| Choose ArcFace's s and m on held-out training videos (validation untouched) | `python -m core.tune_attention`, then train with the printed command | no | about 35 min on a laptop CPU |
| Compare mean pooling and self-attention on validation | `python -m core.evaluate_attention` (plain self-attention, seeds 0-4; `core/evaluate_test.py` and `notebooks/plotting_results.ipynb` pick the best seed from its output). For every trained model: add `--weights "models/*_seed*.pt" --out results/validation_comparison.csv` | no | seconds |
| Test accuracy of the best self-attention seed vs mean pooling | `python -m core.evaluate_test` | no | seconds |
| Report Figure 2 (t-SNE) and other result plots | `notebooks/plotting_results.ipynb` | no | about a minute |
| Embeddings from the large model, MegaDescriptor-L-384 (for `--embeddings data/polarbear_embeddings_L384.npz --out models/L384/<name>_seed<N>.pt` in the commands above) | `python -m core.extract_large_embeddings` | yes | about 55 min on an RTX 2060 |
| Report numbers: Table 1, Figure 1, effective frames, zoo-mate counts | `python report/compute_numbers.py`, then `python report/make_test_figure.py` | no | a few minutes |
| Report Table 2: removing the highest- vs lowest-weighted frames | `python report/frame_removal_experiment.py` | no | about 3 min |
| Report Table 3: frame weights vs value layer | `python report/ablation_experiment.py` | no | a few minutes |

Run the commands from the repo folder. If `data/splits/*.csv` and `data/polarbear_embeddings.npz` already exist, `run_pipeline` skips preprocessing entirely, so **Run All** works without the dataset. To regenerate them, put the dataset in `data/PolarBearVidID/` and call `preprocess.run_pipeline(..., overwrite=True)`.

### Project layout

```
Polar-Bear-Vision-Project/
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── core/                       main pipeline
│   ├── preprocess.py           frames → splits + embeddings
│   ├── extract_large_embeddings.py  the same frames through MegaDescriptor-L-384 (optional, GPU)
│   ├── core_objective.py       baseline: video embeddings, Rank-1, comparison chart
│   ├── learned_attention.py    self-attention model (the original, Cindy's)
│   ├── weights_only_attention.py  self-attention without the value layer (report, Table 3)
│   ├── value_pooling.py        average pooling + a learned value layer (report, Table 3)
│   ├── arcface.py              ArcFace loss: optional training loss for self-attention
│   ├── train_attention.py      trains a model, saves its weights
│   ├── tune_attention.py       chooses ArcFace's s and m on held-out training videos
│   ├── evaluate_attention.py   mean pooling vs the trained models on validation
│   ├── evaluate_test.py        best self-attention seed vs mean pooling on test
│   └── logging_utils.py        colored console logger used by the scripts
├── experiments/                analyses of the baseline
│   ├── heatmaps.py             per-frame matching (and which parts of each frame made a match)
│   ├── background_test.py      bear vs background: does the model use the enclosure?
│   ├── layerwise.py            video embeddings and same- vs other-camera similarities
│   └── zoo_analysis.py         do the mistakes land on zoo-mates?
├── notebooks/
│   ├── preprocess_and_make_comparison.ipynb   runs preprocess + baseline
│   ├── data_understanding.ipynb               explores the splits and embeddings
│   ├── plotting_results.ipynb                 result plots, including the report's t-SNE (Figure 2)
│   └── experiments/                           one notebook per analysis
├── report/                 the final report (report.tex) and the scripts behind its numbers
│   ├── compute_numbers.py          Table 1, effective frames, zoo-mate counts
│   ├── make_test_figure.py         Figure 1 (test accuracy of every run)
│   ├── frame_removal_experiment.py Table 2 (removing high- vs low-weighted frames)
│   └── ablation_experiment.py      Table 3 (frame weights vs value layer)
├── data/
│   ├── PolarBearVidID/     the dataset (you download it; gitignored)
│   ├── splits/             train.csv, validation.csv, test.csv (one row per sampled frame)
│   └── polarbear_embeddings.npz   28,620 × 768 embeddings + labels
├── models/                 trained weights, models/L384/ for the large backbone (gitignored)
├── results/                comparison tables and charts
└── docs/                   project proposal and notes (MegaDescriptor, Swin Transformer)
```

## Method

**Data.** PolarBearVidID has 13 individual polar bears (housed in six zoos), 1,431 video sequences and 138,363 frames, at 12.5 frames per second and at most 100 frames per sequence. Filenames look like `000C01T038F005.jpg`: bear `000`, `C01` (probably camera), `T038` (probably track), frame `F005`. A video sequence is everything before the `F`, e.g. `000C01T038`.

`preprocess.py` (`run_pipeline`):

1. Find every frame and read the bear, video and frame number from its filename.
2. Keep **20 evenly spaced frames** per video (138,363 → 28,620 frames).
3. Split the **videos** 70 / 15 / 15 into train / validation / test (1,001 / 215 / 215 videos), stratified by bear. All frames of a video stay in one split, so the model is never tested on a video it has seen.
4. Save the splits to `data/splits/`.
5. Run every sampled frame through frozen MegaDescriptor-S-224 (Swin-Small, 224 × 224 input) to get a 768-number embedding, and save them to `data/polarbear_embeddings.npz`.

`core_objective.py` (baseline):

6. Average each video's 20 frame embeddings into one video embedding.
7. For each test video, find the most similar training video (cosine similarity) and predict its bear. Report Rank-1 accuracy: the share of test videos whose most similar training video shows the same bear.
8. Plot the result next to MegaDescriptor's reported results on other wildlife datasets.

**Learned temporal self-attention** (`VideoReIDModel` in `learned_attention.py`, the original model) replaces the average: every frame attends to every other frame (a 20 × 20 table), the frames are re-mapped by a learned value layer, then averaged. It is trained on the training videos only (`train_attention.py`: Adam, learning rate 0.001, batch 64, 40 epochs, seeds 0-4) and scored like the baseline: cosine nearest neighbour on the video embedding (`evaluate_attention.py` for validation, `report/compute_numbers.py` for validation and test).

By default it is trained with cross-entropy over the 13 bears. `--loss arcface` (`arcface.py`) trains it for matching instead: the video embedding is made length 1 and must be closer to its own bear's learned direction than to any other by an angular margin, following Deng et al. (CVPR 2019), the loss MegaDescriptor itself was trained with. Its scale s = 16 and margin m = 0.5 were chosen on held-out training videos (`tune_attention.py`), never on validation or test.

To find which part of self-attention changes the accuracy, each part is also trained on its own, with the same settings and cross-entropy: the frame weights without the value layer (`weights_only_attention.py`) and the value layer after plain averaging (`value_pooling.py`). Every experiment is repeated with MegaDescriptor-L-384 (`extract_large_embeddings.py`).

## Timeline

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
| Finalize CONTRIBUTIONS.md | Everyone | Todo |
| Finalize README.md | Everyone | TODO |
| Run every command from a fresh clone | ? | TODO |
| Add pinned versions to requirements.txt | ? | TODO |
| Finalize code map | Everyone | TODO |
| Create results section | Everyone | TODO |

## References
- **Model paper:** Čermák et al., "WildlifeDatasets: An open-source toolkit for animal re-identification", WACV 2024. https://arxiv.org/abs/2311.09118 ([PDF](https://arxiv.org/pdf/2311.09118); results by model size are in Table 5)
- **Backbone paper:** Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021. https://arxiv.org/abs/2103.14030
- **ArcFace loss:** Deng, Guo, Xue & Zafeiriou, "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019. https://arxiv.org/abs/1801.07698
- **Same idea for faces in video:** Yang et al., "Neural Aggregation Network for Video Face Recognition", CVPR 2017. https://arxiv.org/abs/1603.05474
- **Same idea for image sets of people:** Liu, Yan & Ouyang, "Quality Aware Network for Set to Set Recognition", CVPR 2017. https://arxiv.org/abs/1704.03373
- **Temporal pooling vs attention in video person re-ID:** Gao & Nevatia, "Revisiting Temporal Modeling for Video-based Person ReID", 2018. https://arxiv.org/abs/1805.02104 (on MARS, temporal attention and average pooling tie at 83.3% rank-1)
