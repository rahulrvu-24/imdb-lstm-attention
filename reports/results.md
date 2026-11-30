# Results

Test set: 25,000 official IMDB test reviews (movies unseen in training). Means over seeds; ± is the standard deviation.

## Headline

| Model | Test accuracy (%) |
| --- | --- |
| LSTM | 88.17 ± 0.82 |
| BiLSTM | 88.06 ± 0.84 |
| BiLSTM-Attention | 90.18 ± 0.49 |
| TF-IDF + LogReg | 90.54 |
| BiLSTM-Attention + TF-IDF | 91.38 ± 0.18 |

Neural models use the embedding with the best validation accuracy: **GloVe 300d**.

## Every architecture × embedding

| Architecture | Embedding | Truncation | Test acc (%) | Val acc (%) | Star MAE | Best epoch | s/epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BiLSTM | GloVe 300d | head | 87.22 ± 1.18 | 87.07 | 1.56 | 1.7 | 19 |
| BiLSTM-Attention | GloVe 300d | head | 89.64 ± 0.17 | 89.38 | 1.44 | 1.0 | 21 |
| LSTM | GloVe 300d | head | 87.62 ± 0.29 | 86.89 | 1.54 | 2.0 | 12 |
| BiLSTM | GloVe 300d | head_tail | 88.06 ± 0.84 | 87.68 | 1.54 | 1.7 | 19 |
| BiLSTM | IMDB word2vec | head_tail | 87.33 ± 1.38 | 87.16 | 1.58 | 1.3 | 19 |
| BiLSTM | from scratch | head_tail | 86.41 ± 0.92 | 86.24 | 1.65 | 1.0 | 19 |
| BiLSTM-Attention | GloVe 300d | head_tail | 90.18 ± 0.49 | 89.97 | 1.39 | 1.7 | 21 |
| BiLSTM-Attention | IMDB word2vec | head_tail | 90.46 ± 0.12 | 90.13 | 1.41 | 1.3 | 21 |
| BiLSTM-Attention | from scratch | head_tail | 87.21 ± 0.36 | 86.44 | 1.59 | 1.3 | 21 |
| LSTM | GloVe 300d | head_tail | 88.17 ± 0.82 | 87.78 | 1.53 | 1.7 | 12 |
| LSTM | IMDB word2vec | head_tail | 87.22 ± 0.94 | 86.66 | 1.58 | 2.3 | 11 |
| LSTM | from scratch | head_tail | 84.72 ± 1.17 | 84.61 | 1.78 | 1.7 | 12 |

## McNemar tests (per seed)

| A vs B | Seed | Acc A | Acc B | p |
| --- | --- | --- | --- | --- |
| BiLSTM-Attention vs BiLSTM | 7 | 89.62 | 88.08 | 0.0000 |
| BiLSTM-Attention vs BiLSTM | 42 | 90.40 | 87.22 | 0.0000 |
| BiLSTM-Attention vs BiLSTM | 2024 | 90.52 | 88.89 | 0.0000 |
| BiLSTM vs LSTM | 7 | 88.08 | 88.20 | 0.4731 |
| BiLSTM vs LSTM | 42 | 87.22 | 87.34 | 0.5002 |
| BiLSTM vs LSTM | 2024 | 88.89 | 88.98 | 0.5949 |
| BiLSTM-Attention vs TF-IDF + LogReg | 7 | 89.62 | 90.54 | 0.0000 |
| BiLSTM-Attention vs TF-IDF + LogReg | 42 | 90.40 | 90.54 | 0.4535 |
| BiLSTM-Attention vs TF-IDF + LogReg | 2024 | 90.52 | 90.54 | 0.8947 |
| BiLSTM-Attention + TF-IDF vs TF-IDF + LogReg | 7 | 91.18 | 90.54 | 0.0000 |
| BiLSTM-Attention + TF-IDF vs TF-IDF + LogReg | 42 | 91.44 | 90.54 | 0.0000 |
| BiLSTM-Attention + TF-IDF vs TF-IDF + LogReg | 2024 | 91.52 | 90.54 | 0.0000 |

## Truncation: first 400 tokens vs first + last half

| Architecture | Truncation | Test acc (%) | Reviews > 400 tokens (%) |
| --- | --- | --- | --- |
| LSTM | head_tail | 88.17 | 85.11 |
| LSTM | head | 87.62 | 82.31 |
| BiLSTM | head_tail | 88.06 | 84.45 |
| BiLSTM | head | 87.22 | 81.20 |
| BiLSTM-Attention | head_tail | 90.18 | 88.37 |
| BiLSTM-Attention | head | 89.64 | 87.02 |

## Robustness: original vs minimally edited reviews

| Model | Set | Original acc | Edited acc | Drop | Both right |
| --- | --- | --- | --- | --- | --- |
| LSTM | all | 89.3 | 65.3 | 24.1 | 54.9 |
| LSTM | contrast | 89.3 | 60.9 | 28.4 | 50.8 |
| LSTM | counterfactual | 89.3 | 69.6 | 19.7 | 59.0 |
| BiLSTM | all | 88.9 | 63.5 | 25.3 | 52.7 |
| BiLSTM | contrast | 88.9 | 59.3 | 29.6 | 48.7 |
| BiLSTM | counterfactual | 88.9 | 67.8 | 21.1 | 56.7 |
| BiLSTM-Attention | all | 90.4 | 73.5 | 16.9 | 64.2 |
| BiLSTM-Attention | contrast | 90.4 | 68.0 | 22.5 | 59.0 |
| BiLSTM-Attention | counterfactual | 90.4 | 79.0 | 11.4 | 69.5 |
| TF-IDF + LogReg | all | 91.0 | 53.8 | 37.2 | 45.1 |
| TF-IDF + LogReg | contrast | 91.0 | 49.8 | 41.2 | 41.2 |
| TF-IDF + LogReg | counterfactual | 91.0 | 57.8 | 33.2 | 49.0 |
| BiLSTM-Attention + TF-IDF | all | 91.5 | 66.2 | 25.3 | 58.1 |
| BiLSTM-Attention + TF-IDF | contrast | 91.5 | 61.6 | 29.9 | 53.9 |
| BiLSTM-Attention + TF-IDF | counterfactual | 91.5 | 70.8 | 20.7 | 62.4 |

## Attention erasure (BiLSTM-Attention)

Share of predictions that flip after deleting k words.

| k | Method | Flip rate (%) | Mean |Δp| |
| --- | --- | --- | --- |
| 1 | attention | 7.0 | 0.070 |
| 1 | random | 0.7 | 0.005 |
| 1 | baseline words | 2.9 | 0.029 |
| 3 | attention | 12.1 | 0.126 |
| 3 | random | 1.0 | 0.011 |
| 3 | baseline words | 5.5 | 0.058 |
| 5 | attention | 15.1 | 0.160 |
| 5 | random | 1.8 | 0.014 |
| 5 | baseline words | 7.6 | 0.079 |
| 10 | attention | 21.7 | 0.224 |
| 10 | random | 1.8 | 0.023 |
| 10 | baseline words | 10.3 | 0.112 |

## Accuracy by review length

| Model | Bucket | Reviews | Acc (%) |
| --- | --- | --- | --- |
| LSTM | 151-300 | 9833 | 88.15 |
| LSTM | 301-400 | 2369 | 87.98 |
| LSTM | <=150 | 9500 | 89.31 |
| LSTM | >400 (cut) | 3298 | 85.11 |
| BiLSTM | 151-300 | 9833 | 88.07 |
| BiLSTM | 301-400 | 2369 | 87.00 |
| BiLSTM | <=150 | 9500 | 89.57 |
| BiLSTM | >400 (cut) | 3298 | 84.45 |
| BiLSTM-Attention | 151-300 | 9833 | 90.00 |
| BiLSTM-Attention | 301-400 | 2369 | 90.11 |
| BiLSTM-Attention | <=150 | 9500 | 91.02 |
| BiLSTM-Attention | >400 (cut) | 3298 | 88.37 |
| TF-IDF + LogReg | 151-300 | 9833 | 90.42 |
| TF-IDF + LogReg | 301-400 | 2369 | 90.67 |
| TF-IDF + LogReg | <=150 | 9500 | 91.14 |
| TF-IDF + LogReg | >400 (cut) | 3298 | 89.11 |
| BiLSTM-Attention + TF-IDF | 151-300 | 9833 | 91.21 |
| BiLSTM-Attention + TF-IDF | 301-400 | 2369 | 91.39 |
| BiLSTM-Attention + TF-IDF | <=150 | 9500 | 92.07 |
| BiLSTM-Attention + TF-IDF | >400 (cut) | 3298 | 89.90 |

## Figures

![accuracy](figures/accuracy.png)
![robustness](figures/robustness.png)
![length](figures/length.png)
![erasure](figures/erasure.png)
