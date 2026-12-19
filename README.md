# Predicting the Next Song from Listening History

Given someone's last 20 Spotify plays, can a neural network predict the audio features of the song they'll play next?

This was our final project for **CS 852: Foundations of Neural Networks** at the University of New Hampshire (Fall 2026), built by **Miguel Soto Gonzalez** and **Jack Shippee**. We compared two transformer models and two MLPs against three simple baselines, on ten years of real listening history.

## The task

Listening history is cut into sliding windows of 21 consecutive plays. The model sees the first 20 and predicts 12 audio features of the 21st:

`danceability`, `energy`, `loudness`, `mode`, `tempo`, `valence`, `acousticness`, `instrumentalness`, `speechiness`, `year`, `popularity`, `duration_ms`

Features are z-scored, and the data is split by time (72% train, 8% validation, 20% test), so every model is tested on plays that happened after everything it trained on.

## Models

| Model | Author | Idea |
|---|---|---|
| **WinTransformer** | Miguel | Standard transformer encoder over the 20-play window |
| **SessionPoolTransformer** | Miguel | Custom transformer that pools plays into listening sessions before predicting |
| Standard MLP | Jack | Flattened window into a feed-forward network |
| Time Weighted MLP | Jack | MLP that weights recent plays more heavily |

**Baselines:** repeat the last song, always predict the average (0 after z-scoring), and the average of the 20-play window.

## Results

RMSE on the test set (lower is better). "Sig." means the model beat the baselines in a paired t-test.

| Model | All plays | Sig. | First-time plays | Sig. |
|---|---|---|---|---|
| Last song | 1.278 ± 0.002 | | 1.270 ± 0.019 | |
| Always 0 | 1.034 ± 0.002 | | 1.158 ± 0.016 | |
| Window average | 0.992 ± 0.002 | | 1.061 ± 0.015 | |
| Standard MLP | 0.970 ± 0.002 | ✓ | 1.020 ± 0.015 | ✓ |
| Time Weighted MLP | 0.969 ± 0.002 | ✓ | **1.018 ± 0.015** | ✓ |
| WinTransformer | 0.964 ± 0.002 | ✓ | 1.020 ± 0.015 | ✓ |
| **SessionPoolTransformer** | **0.962 ± 0.002** | ✓ | 1.022 ± 0.015 | ✓ |

**Takeaways**
- All four networks beat every baseline with statistical significance. The best baseline, the window average, is already hard to beat.
- The SessionPoolTransformer had the lowest error on all plays, about 3% below the window average.
- On **first-time plays** (songs the listener had never played before), every network still beat the baselines by about 4%, so the models learn something about taste, not just repeats.
- The gaps between the four networks are small, which suggests the 20-play window carries a limited amount of signal about the next song.

## Repository contents

- `next_song_MODELS.ipynb`: data preparation, the four networks, training, evaluation (RMSE, paired t-tests, plots), and best/median/worst example predictions
- `extract_windows.ipynb`: builds `plays.csv` by joining Spotify streaming history with song audio features

## Data

The listening history used for this project is private and is **not included**. To run the project on your own data:

1. Request your **Extended Streaming History** from Spotify through the privacy settings on your account page.
2. Download the [550K Spotify Songs dataset from Kaggle](https://www.kaggle.com/datasets/serkantysz/550k-spotify-songs-audio-lyrics-and-genres) for the audio features.
3. Run `extract_windows.ipynb` to build `plays.csv`.

## How to run

1. Open `next_song_MODELS.ipynb` in Google Colab.
2. Set the runtime to a GPU (Runtime → Change runtime type → T4 GPU).
3. Run all cells, and upload your `plays.csv` when the upload cell asks for it.

Built with Python, PyTorch, pandas, NumPy, SciPy, and Matplotlib.
