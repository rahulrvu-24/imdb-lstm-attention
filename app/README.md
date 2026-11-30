---
title: IMDB LSTM vs BiLSTM vs Attention
emoji: 🎬
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: LSTM, BiLSTM and BiLSTM-Attention on IMDB reviews
---

# IMDB sentiment: LSTM vs BiLSTM vs BiLSTM-Attention

Paste a movie review and compare three recurrent classifiers, a TF-IDF baseline and
their ensemble. BiLSTM-Attention's weights are shown over the words it read. The
"Flip test" tab runs every model on IMDB reviews that were edited to flip their
sentiment.

Models: set the `MODEL_REPO` variable in the Space settings to the Hub repo the
Kaggle run exported to. Code and full report:
https://github.com/rahulrvu-24/imdb-lstm-attention
