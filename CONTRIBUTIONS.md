# Project Contributions

## Team Members
* **Shizuka** (`@shizuka-takao`)
* **My** (`@myn13`)
* **Cindy** (`@Lypho2012`)
* **Kavita** (`@kaviballani`)

---

## Presentation Slide Breakdown

| Slide # | Section / Topic | Presenter 
| :--- | :--- | :--- 
| 1 | Project name & Members| 
| 2 | The question | Cindy 
| 3 - 4 | Data and baseline | My
| 5 | What we did | Shizuka
| 6 | The result | Kavita
| 7 | Where it fails | Cindy

## Shizuka Takao
- Extended `src/core/train_attention.py` to support command-line arguments, implemented `src/core/arcface.py` and `sorce/core/evaluate_attention.py`, and conducted multi-seed training and hyperparameter tuning
- Ran exploratory experiments to investigate why learned temporal attention underperformed mean pooling, including frame importance (`src/experiments/frame_removal_experiment.py`) and background influence (`src/notebooks/experiments/background_check.ipynb`)
- Prepared slides for Part 3 (Method) and drafted Part 4 (Results) of the presentation, and prepared slides for the final video
- Contributing in finalizing the README

## Cindy Zhang
- Implemented learned attention layer in `src/core/learned_attention.py`.
- Combined learned attention with MegaDescriptor to create video identification model.
- Graphed results of learned attention model versus MegaDescriptor for analysis in `src/notebooks/plotting_results.ipynb`.
- Contributing in finalizing the README

## My Nguyen
- Preprocess data src/core/preprocess.py
- Implemented src/core/core_objective.py to perform MegaDescriptor on polar bear data 
- Participated in finalizing the report
- Contributing in finalizing the README and run fresh clone

## Kavita Ballani
- Wrote the training loop for Cindy's learned attention model (data loading and training on the cached embeddings).
- Reworked the results slides and added src/experiments/results_for_presentation.py, which produces the presentation figures
- Wrote script and edited video for video submission
- Contributing in finalizing the README
