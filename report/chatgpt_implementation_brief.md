# Instructions for ChatGPT

I am preparing a class presentation (UC Irvine, CS 117: Project in Computer Vision) on our project about identifying individual polar bears from videos. Below is a precise description of how everything was implemented, taken directly from our code.

Please:
1. Explain each section to me step by step, in simple words, as if to an undergraduate who knows basic Python and machine learning.
2. For each step, explain **why** we did it this way and what would change if we had done it differently.
3. Afterwards, ask me questions a professor might ask about each part, one at a time, and correct my answers.

Rules: use only the facts in this document. If something is not stated here, say that you don't know instead of guessing. Keep the exact numbers as written.

---

# 0. The project in one paragraph

**Research question:** does learned temporal attention (a model that learns how much each video frame should count) combine frame embeddings better than simply averaging them (average pooling)?

**Answer:** no. With a frozen MegaDescriptor backbone, self-attention is not reliably better than averaging on the test set. Self-attention puts most of its weight on 4–5 of the 20 frames, and taking the model apart shows that these frame weights lower accuracy. The only part that helps is its value layer, a learned linear transformation of the embeddings. Trained on its own after averaging (no attention at all), this layer gives the best results in the study. Much of the identity information comes from the zoo enclosure and camera view, which are the same in every frame.

---

# 1. Dataset, frame sampling, and splits

- **Dataset:** PolarBearVidID. 13 polar bears from 6 zoos in Germany and Austria; 1,431 videos; 138,363 frames recorded at 12.5 frames per second.
- **Frames:** each frame is a 256 × 128 pixel crop around one bear (256 wide, 128 tall).
- **Video lengths:** 28 to 100 frames (mean 96.7); 1,242 videos have exactly 100 frames.
- **File names:** `<3-digit bear ID>C<number>T<number>F<frame number>.jpg`. The part before `F` is the video (sequence) ID. We assume the `C` number is the camera.
- **Sampling 20 frames per video:** the frames of each video are sorted by frame number, and 20 evenly spaced positions are picked with `np.linspace(0, n - 1, 20, dtype=int)`, so the first and last frames are always included. Total: 1,431 × 20 = 28,620 frames, covering about 2–8 seconds per video.
- **Split:** done **by video, not by frame**, with scikit-learn's `train_test_split`, stratified by bear, `random_state=42`. First 70% train vs. 30% rest, then the rest split 50/50 into validation and test. This gives **1,001 / 215 / 215 videos**.
  - All 20 frames of a video are in the same split, so no near-identical frames leak from training into testing.
  - Each bear appears in every split in about the same proportion.
  - **Closed-set:** the same 13 bears are in all splits; the task is "which of the 13 known bears is this?"

---

# 2. Frame embeddings and pixel normalization

**Model:** `timm.create_model("hf-hub:BVRA/MegaDescriptor-S-224", pretrained=True)`.
- A Swin-Small transformer trained by its authors (Čermák et al., WACV 2024) with the ArcFace loss on public wildlife datasets. It never saw these 13 bears.
- `.eval()` turns off training-only behaviour, and `.requires_grad_(False)` **freezes** it: its weights are never changed, so the same frame always gives the same embedding.
- Frames are processed in batches of 32 inside `torch.inference_mode()`.

**Preprocessing of every frame (torchvision transforms, in this order):**

1. `Image.convert("RGB")`: makes sure the image has 3 color channels.
2. `T.Resize((224, 224))`: **stretches** the frame to a square. The aspect ratio is not kept.
   - Width 256 → 224 (× 0.875), height 128 → 224 (× 1.75), so the bear looks about 2 times taller relative to its width.
   - Default bilinear interpolation. Enlarging creates estimated pixels, not new detail.
3. `T.ToTensor()`: converts pixel values 0–255 into floats 0–1 (divides by 255) and changes the layout from height × width × channels to channels × height × width.
4. `T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`: computes `x' = (x − 0.5) / 0.5` per channel, giving the range −1 to +1.
   - Black (0) → −1; mid-gray (128) → about 0 (0.004); white (255) → +1.
   - Example pixel (R, G, B) = (200, 100, 50) → after ÷255: (0.784, 0.392, 0.196) → after Normalize: (0.569, −0.216, −0.608).
   - These constants follow the example on MegaDescriptor's model card. They are **not** the ImageNet constants (mean 0.485/0.456/0.406, std 0.229/0.224/0.225). Because they are the same for all 3 channels, this is only a shift and scale; colors don't change relative to each other.
   - Why it matters: the frozen model was trained on inputs scaled this way and cannot adapt to a different scale.

**Output:** one embedding of 768 numbers per frame, saved once to `data/polarbear_embeddings.npz` (28,620 × 768, plus file path, bear ID, sequence ID, and split for every frame). Every later step reads this file; images are not used again.

**Embedding lengths vary a lot:** the L2 norm (length) of a frame embedding ranges from 5.6 to 41.8 (median 17.5).

**Larger backbone (to check that findings don't depend on the backbone):** MegaDescriptor-L-384 (Swin-Large).
- Identical pipeline, but `T.Resize((384, 384))` and batch size 16.
- Gives 1,536 numbers per frame for the same 28,620 frames in the same order (`data/polarbear_embeddings_L384.npz`).
- Embedding lengths range from 3.5 to 43.5 (median 15.8).

The two backbones are called **S-224** and **L-384** below.

---

# 3. From frames to a video tensor

`load_video_features()` groups the 28,620 rows by (bear, video, split), sorts each video's frames by frame number, and stacks them into a tensor of shape **[1,431 videos, 20 frames, d]**, where d = 768 or 1,536.

Bear labels 0–12 are assigned by sorted bear ID.

---

# 4. Baseline: average pooling + cosine nearest neighbour (nothing is trained)

1. **Video embedding:** the mean of the video's 20 frame embeddings, then divided by its L2 length so that it has length 1.
2. **Gallery and queries:** the 1,001 training videos are the gallery. The validation (or test) videos are the queries.
3. **Matching:** `sklearn.metrics.pairwise.cosine_similarity(queries, gallery)`. For each query, the most similar training video (argmax) is found, and its bear is the prediction.
   - Cosine similarity measures the angle between two vectors (1 = same direction), not their length.
4. **Rank-1 accuracy:** the percentage of query videos predicted correctly.
   - Chance is 1/13 = 7.69%.
   - With 215 queries, one video = 0.47 percentage points.

**Results:**

| Backbone | Validation | Test |
|---|---|---|
| S-224 | 88.84% | 90.23% |
| L-384 | 90.70% | 92.56% |

---

# 5. Learned self-attention model (`core/learned_attention.py`, written by teammate Cindy)

```python
# X: [batch, 20, d]  (frame embeddings of each video)
Q = nn.Linear(d, d)(X)              # queries
K = nn.Linear(d, d)(X)              # keys
V = nn.Linear(d, d)(X)              # values ("value layer")
A = softmax(Q @ K.transpose / sqrt(d), dim=-1)   # [batch, 20, 20]; each row sums to 1
attended = A @ V                    # [batch, 20, d]
z = attended.mean(dim=1)            # video embedding [batch, d]
logits = nn.Linear(d, 13)(z)        # bear classifier
return logits, z
```

- Row i of A says how much frame i takes from each of the 20 frames.
- It has a single attention head and no positional encoding (frame order is not used).
- It has **no** residual connection, LayerNorm, or feed-forward layer: it is one attention layer, not a full Transformer block.
- Every linear layer has a bias.
- **Parameters for d = 768:** 3 × (768 × 768 + 768) + (768 × 13 + 13) = 1,781,773 ≈ 1.8 million. For d = 1,536 it is about 7.1 million.

**Key math (why self-attention is a weighted average):**

z = (1/20) Σ_i Σ_j A_ij v_j = Σ_j w_j v_j, with w_j = (1/20) Σ_i A_ij

- w_j is the average attention that frame j receives (the column mean of A), and the weights sum to 1.
- So the model learns two things:
  - **(a) frame weights w_j:** how much each frame counts;
  - **(b) the value layer:** v_j = W_V x_j + b_V, how each frame's embedding is transformed.
- Average pooling is the special case where every w_j = 1/20 and there is no value layer.

---

# 6. Training

- **Data:** only the 1,001 training videos. MegaDescriptor stays frozen; only the attention layers and the classifier are trained.
- **Settings:** `torch.manual_seed(seed)`; Adam optimizer, learning rate 0.001, batch size 64, 40 epochs. The training videos are reshuffled every epoch.
- **Loss:** `nn.CrossEntropyLoss` on the 13-bear logits.
- **What we did not use:** weight decay, learning-rate schedule, early stopping.
- **Evaluation:** after training, the classifier is thrown away. The video embedding z is matched with cosine nearest neighbour exactly like the baseline, in eval mode with no gradients.
- **Seeds:** every model is trained 5 times (seeds 0–4) on each backbone, because results depend on the random starting point. Weights are saved as `models/temporal_attention_seed{0..4}.pt`.

---

# 7. ArcFace variant (`core/arcface.py`)

**Motivation:** plain self-attention is trained to classify, but evaluated by cosine matching. ArcFace trains the embedding directly for angle-based matching.

**How it works (`ArcFaceHead(d, 13, s, m)`):**
1. It has a learned matrix W of shape [13, d], with one "home direction" per bear (Xavier initialization).
2. cos θ_j = normalize(z) · normalize(W_j), clamped to the open interval (−1, 1).
3. **Own bear y:** the logit is s · cos(θ_y + m), computed as cos θ cos m − sin θ sin m.
   - If θ_y + m would pass 180°, the fallback is cos θ − m · sin(m), as in the official insightface code.
4. **Every other bear j:** the logit is s · cos θ_j.
5. The logits go into `CrossEntropyLoss`. The model's own `Linear(d, 13)` classifier is not used, and the ArcFace head is discarded after training.

So the video must be closer in angle to its own bear than to any other bear **by an extra margin m** (in radians). s is a scale factor that sharpens the softmax.

**Chosen settings:** s = 16, m = 0.5 (about 28.6°).

**Effect on frame weights:**

| | Effective frames, plain | Effective frames, + ArcFace | Largest weight, plain | Largest weight, + ArcFace |
|---|---|---|---|---|
| S-224 | 4.6 | 8.9 | 48% | 28% |
| L-384 | 4.0 | 10.1 | 52% | 25% |

---

# 8. Choosing s and m without touching validation or test (`core/tune_attention.py`)

1. `heldout_split()`: from **each bear's training videos**, randomly mark 20% as "held-out" (numpy random generator, seed 0). This gives 202 held-out videos and 799 for fitting.
2. **Grid, fixed in advance:** s ∈ {16, 32, 64} × m ∈ {0.1, 0.3, 0.5}, each with seeds 0, 1, 2.
   - Each run trains on the 799 videos and scores Rank-1 with the held-out videos as queries and the 799 as gallery.
3. **Pick the best:** the setting with the highest mean held-out Rank-1 (on a tie, the one with the better worst seed). Result: **s = 16, m = 0.5**, used for both backbones.
4. **Retrain:** then train on all 1,001 training videos with seeds 0–4.

The learning rate, batch size, and number of epochs were fixed, not tuned.

- **Validation** is used only to compare methods.
- **Test:** after all settings were fixed, every saved model was evaluated on the test set **once**.
- **Reporting:** the mean of the 5 seeds, plus the lowest and highest seed.

---

# 9. Measuring how many frames the model uses

- **Frame weights:** per video, w_j = the column mean of A (`A.mean(dim=1)` in PyTorch).
- **Effective number of frames:** N_eff = 1 / Σ_j w_j², averaged over the validation videos.
  - 20 = all frames weighted equally; 1 = one frame gets everything.
  - Example: 4 frames at 25% each → 1 / (4 × 0.0625) = 4.
- **Largest weight:** max_j w_j, averaged over videos.

---

# 10. Main results (Rank-1 %, mean of 5 seeds, lowest–highest in parentheses)

| Backbone | Method | N_eff | Validation | Test |
|---|---|---|---|---|
| S-224 | Average pooling | 20 | 88.84 | 90.23 |
| S-224 | Self-attention | 4.6 | 84.93 (82.3–87.0) | 87.72 (86.0–89.8) |
| S-224 | Self-attention + ArcFace | 8.9 | 89.02 (87.0–90.7) | 90.33 (87.9–93.0) |
| L-384 | Average pooling | 20 | 90.70 | 92.56 |
| L-384 | Self-attention | 4.0 | 91.91 (91.6–92.6) | 91.44 (88.8–93.0) |
| L-384 | Self-attention + ArcFace | 10.1 | 91.35 (89.3–92.6) | 92.37 (91.2–94.0) |

**Key observations:**
- On S-224, all 5 test runs of plain self-attention are below average pooling. For every other model, the test runs fall on both sides of the average pooling line.
- On L-384, self-attention beats averaging on validation in all 5 runs, but loses on test.
- Self-attention with ArcFace on S-224 is +0.10 points on test, which is less than one video.
- Switching S-224 → L-384 improves average pooling by 1.86 (validation) and 2.33 (test) points, more than any learned model adds.
- **Differences between seeds are as large as differences between methods.** For example, self-attention + ArcFace on S-224 ranges from 87.9% to 93.0% on test, and its best-validation seed has the worst test score. That is why we report averages over seeds rather than picking one model.

The report's figure shows every test run as a dot per method, with the seed mean as a tick and average pooling as a dashed line.

---

# 11. Taking self-attention apart (frame weights vs. value layer)

For each trained plain self-attention model (5 seeds × 2 backbones), we built two new video embeddings and matched them as usual:
- **Weights only:** z = Σ_j w_j x_j. This uses the learned frame weights on the **original** embeddings, with no value layer.
- **Value layer only:** z = W_V x̄ + b_V, where x̄ is the plain average of the 20 frames. Because the value layer is linear, this is identical to averaging the 20 value vectors with equal weights.

| Weights | Value layer | S-224 Val | S-224 Test | L-384 Val | L-384 Test |
|---|---|---|---|---|---|
| Equal | none (= average pooling) | 88.84 | 90.23 | 90.70 | 92.56 |
| Learned | none | 80.37 | 84.65 | 88.19 | 89.49 |
| Learned | learned (= full model) | 84.93 | 87.72 | 91.91 | 91.44 |
| Equal | learned | **89.77** | **91.91** | **92.74** | **93.30** |

- **Weights only** is below average pooling in **20 of 20** cases (5 seeds × validation/test × 2 backbones).
- **Value layer only** is above average pooling in **18 of 20** cases.
- **Conclusion:** the frame weights hurt and the value layer helps. The useful part learns a better embedding, not a better way to combine frames.
- **Interpretation (not proven):** the value layer, trained to separate the 13 bears, likely strengthens the embedding directions that differ between bears.

**Follow-up experiment: each part trained on its own from scratch** (scored by `report/ablation_experiment.py`).

The two parts above were taken from models where they were trained *together*. To check each part on its own, we trained two new models from scratch:

```python
# Weights only (core/weights_only_attention.py): self-attention with NO value layer
A = softmax(Linear_Q(X) @ Linear_K(X).transpose / sqrt(d))   # same query and key layers as self-attention
w = A.mean(dim=1)                                            # w_j = average attention frame j receives
z = (w[..., None] * X).sum(dim=1)                            # weighted average of the ORIGINAL embeddings

# Value only (core/value_pooling.py): average pooling + value layer, NO queries and keys
z = nn.Linear(d, d)(X.mean(dim=1))

logits = nn.Linear(d, 13)(z)   # classifier in both, used only for training
```

- Both use the same layers and training settings as self-attention (Adam, lr 0.001, batch 64, 40 epochs, cross-entropy, seeds 0–4, both backbones). Nothing was tuned for them.
- Matching uses z with cosine nearest neighbour, as always.
- **Control:** the value-only model with its random starting weights, not trained.

| | S-224 Val | S-224 Test | L-384 Val | L-384 Test | Effective frames (S / L) |
|---|---|---|---|---|---|
| Average pooling | 88.84 | 90.23 | 90.70 | 92.56 | 20 / 20 |
| Full self-attention | 84.93 | 87.72 | 91.91 | 91.44 | 4.6 / 4.0 |
| Weights only, taken from self-attention | 80.37 | 84.65 | 88.19 | 89.49 | 4.6 / 4.0 |
| Value layer, taken from self-attention | 89.77 | 91.91 | 92.74 | 93.30 | 20 / 20 |
| **Weights only, trained alone** | 78.14 | 81.77 | 85.49 | 84.84 | **2.3 / 1.6** |
| **Value layer, trained alone** | **90.60** | **93.77** | **94.05** | **93.49** | 20 / 20 |
| Value layer, untrained (control) | 87.72 | 89.12 | 90.98 | 92.84 | 20 / 20 |

- **Weights only, trained alone, is below average pooling in 20 of 20 runs** (5 seeds × validation/test × 2 backbones). Without a value layer, the weights collapse even further, onto about 2 frames.
- **Value layer, trained alone, is above average pooling in 20 of 20 runs.** It is the best model in the study, and it uses no attention at all.
- **The untrained control stays close to average pooling**, so the gain comes from *training* the layer, not from adding a layer.
- **Training accuracy:** all three trained models classify at least 99.7% of the training videos correctly, yet they generalize very differently. So the difference is in how the frames are combined, not in overfitting the classifier as such.
- **Honesty caveat:** we planned these experiments *after* seeing the take-apart results, including their test numbers. Their settings were copied, not tuned, but their test results should be read as exploratory.

---

# 12. Analyses explaining *why* (all on the validation set; test is never used for these)

**(a) Per-frame matching** (`experiments/heatmaps.py`, S-224, average pooling).
- For each validation video, each of its 20 frame embeddings is compared on its own (cosine) with the training video embeddings, and gets the bear of its nearest training video.
- Average pooling makes 24 validation mistakes out of 215.
- In correctly identified videos, a median of 90% of frames are individually correct; in wrong videos, 42.5%.
- In 6 of the 24 wrong videos, at least half the frames are individually correct, but the average still points to the wrong bear.
- So in principle, better frame weighting could fix some mistakes. Self-attention doesn't do this; it collapses onto a few frames instead.

**(b) Overfitting.**
- All 10 plain self-attention models (5 seeds × 2 backbones) classify 100% of the training videos correctly.
- With only 1,001 training videos, the model can separate them by relying on a few frames each, which doesn't carry over to new videos.

**(b2) Frame-removal test** (`report/frame_removal_experiment.py`, the proposal's second question: do the weights mark the frames that matter?).
- For each plain self-attention model (5 seeds × 2 backbones), the weights of each validation video are w_j = mean_i A_ij.
- From each validation video, remove the k highest-weighted, k random (20 draws), or k lowest-weighted frames, for k = 1, 5, 10. The gallery keeps all 20 frames.
- Score the shortened videos with the same model, and also with plain averaging of the remaining frames.
- Validation Rank-1 of self-attention (mean of 5 seeds):

| Removed | S-224 high | random | low | L-384 high | random | low |
|---|---|---|---|---|---|---|
| 0 | 84.93 | | | 91.91 | | |
| 1 | 84.84 | 84.76 | 85.02 | 89.30 | 91.74 | 91.91 |
| 5 | 84.56 | 84.59 | 84.93 | 90.14 | 91.02 | 91.72 |
| 10 | 79.81 | 83.86 | 84.74 | 88.74 | 90.18 | 91.72 |

- The highest 1 / 5 / 10 frames hold about 50% / 86% / 95% of the weight.
- **S-224:** removing the top 5 frames does no more harm than removing 5 random frames. A clear difference appears only at 10 frames.
- **L-384:** removing the single top frame costs 2.6 points, against 0.2 for a random frame, so this model leans on its top frame. But for plain averaging, that frame is no more useful than a random one (90.60% vs. 90.80%).
- Removing 5 random frames costs self-attention less than 1 point on either backbone, because the frames of a video are nearly the same.
- **Conclusion:** the learned weights are a weak guide to which frames matter.

**(c) t-SNE plot** (Cindy's notebook).
- It plots the video embeddings z of plain self-attention, seed 2 (the best validation seed on S-224), L2-normalized.
- `sklearn.manifold.TSNE(n_components=2, perplexity=15, metric="cosine", random_state=42)` is run on all 1,431 videos. Color = bear, marker shape = split.
- Each bear forms its own cluster; training videos form tight clusters; most validation and test videos fall inside their bear's cluster. Clusters of bears from the same zoo sit next to each other, except bear 012, which sits closer to bear 002 than to its zoo-mates 010 and 011.
- Because distances between clusters in t-SNE are not reliable, this was checked in the original space (next point).

**(d) Zoo-mates.**
- **Zoos** (from the dataset's `animal_db.csv`): bears 000–001, 002–003, 004–005, 006–007, and 008–009 are pairs; 010, 011, and 012 share one zoo.
- **Bear centroid:** the mean of the bear's unit-length training video embeddings, normalized again. The nearest other centroid is found by cosine similarity.
- **Nearest other bear is a zoo-mate:** for 11 of 13 bears with self-attention (seed 2), and 6 of 13 with average pooling.
  - Chance is about 1.3: 10 bears have 1 zoo-mate among 12 other bears, and 3 bears have 2, so 10/12 + 6/12 = 1.33.
- **Mistakes go to zoo-mates:** a random wrong bear would be a zoo-mate about 11% of the time.
  - Average pooling: 11 of its 24 validation mistakes are zoo-mates (2.6 expected by chance).
  - Self-attention: 47% of its mistakes across the 5 seeds (76 of 162).
- **Hardest bear:** Tonja, correct in 11 of 16 validation videos. All 5 mistakes are predicted as Hertha, who lives in the same enclosure.

**(e) Background test** (`experiments/background_test.py`, S-224, average pooling, nothing trained).

*Finding the bear:*
- Model: torchvision Mask R-CNN (ResNet-50-FPN v2, COCO weights). Frames are upscaled about 2× for detection (`min_size=256`).
- The bear mask is the union of all detections from 10 COCO animal classes with score ≥ 0.5.
- Frames where the best score is < 0.5, or the mask covers < 2% of the frame, are removed from **every** version.

*Versions of each frame:*
- **Bear only:** everything except the bear is painted gray 128.
- **Background only:** the bear mask is grown by 4 pixels so no fur remains, then painted gray 128.
- **Outline only (control):** the bear's shape is drawn in light gray 230 on gray 128, with no color or texture. The "background only" hole still has the bear's shape, and this version measures how much that shape alone reveals.
- Gray 128 is used because it becomes about 0 after the pixel normalization, the most neutral input.

*Setup:*
- 5 of the 20 frames per video (positions 0, 4, 8, 12, 16), because Mask R-CNN is slow on a CPU.
- Training and validation videos only, with the same edit applied to gallery and queries.

*Validation Rank-1:*

| Version | Rank-1 |
|---|---|
| Original | 84.65% |
| Bear only | 77.67% |
| Background only | 72.09% (about 9 times chance) |
| Outline only | 38.60% |
| Chance | 7.69% |

Caveat: gray areas look unnatural to the model, so every edited version loses some accuracy just from the edit. Compare the versions with each other.

**(f) Camera view.**
- The `C` number in the sequence ID is assumed to be the camera. Cameras are only compared within the same bear, because the same number is a different place for different bears.
- **Median cosine similarity** between validation and training video embeddings (average pooled):
  - same bear, same camera: 0.51
  - same bear, other camera: 0.40
  - zoo-mates: 0.37
- **Same-camera matches dominate:** for 97% of validation videos, the most similar training video of the correct bear comes from the same camera, although only 57% of that bear's training videos do.
- So the baseline often succeeds by finding the same bear filmed from the same view, against the same background.

**Why this explains the main result:** the enclosure and camera view appear in every frame, so averaging already keeps that information. Picking only a few frames keeps it too, but throws away other views of the bear that could help separate zoo-mates.

**(g) Context.** Our baseline's validation accuracy would rank 12th of 30 among the per-image results reported for MegaDescriptor-S-224 on 29 other wildlife datasets (Čermák et al., WACV 2024, Table 5). This comparison is only rough: theirs is per image, and their animals were in MegaDescriptor's training data, while ours were not.

---

# 13. Limitations

- **Same places in training and testing:** the same 13 bears and the same enclosures and cameras appear in all splits, so accuracy may be higher than for a bear filmed somewhere new.
- **Small test set:** with only 215 query videos, differences under about 2 percentage points are within the variation between seeds.
- **Stretched frames:** frames go from 256 × 128 to a square, which distorts the bear. Padding was not tested.
- **Frozen backbone:** MegaDescriptor itself was never fine-tuned on our data.

**Future work:**
- Test "average pooling + value layer" on a split that holds out one camera per bear, to see whether it recognizes the bear rather than the scene.
- Fine-tune the backbone.
- Keep the aspect ratio.

---

# 14. Where things are in the code

| What | File |
|---|---|
| Frame sampling, split, S-224 extraction and normalization | `core/preprocess.py` |
| L-384 extraction | `core/extract_large_embeddings.py` |
| Average pooling baseline and Rank-1 | `core/core_objective.py` |
| Self-attention model | `core/learned_attention.py` |
| Each part trained alone (follow-up) | `core/weights_only_attention.py`, `core/value_pooling.py`, `report/ablation_experiment.py` |
| Training, video tensor, scoring | `core/train_attention.py` |
| ArcFace head | `core/arcface.py` |
| Hyperparameter search on held-out training videos | `core/tune_attention.py` |
| Per-frame matching | `experiments/heatmaps.py` |
| Frame-removal test | `report/frame_removal_experiment.py` |
| Background test | `experiments/background_test.py` |
| Zoo analysis | `experiments/zoo_analysis.py` |
| Camera analysis | `experiments/layerwise.py` |
| Numbers in the report (Table 1 val/test scores, effective frames, largest weight, zoo counts) | `report/compute_numbers.py` |
| Figure 1 (test accuracy of every run) | `report/make_test_figure.py` |
