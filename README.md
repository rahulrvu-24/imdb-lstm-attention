# IMDB sentiment: LSTM vs BiLSTM vs BiLSTM-Attention

![CI](https://github.com/rahulrvu-24/imdb-lstm-attention/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://huggingface.co/spaces/rahulk05/imdb-lstm-attention. All three models run in your browser.

Three recurrent sentiment classifiers trained on Stanford's IMDB movie reviews, compared
against a TF-IDF baseline. This project upgrades my CIE-3 version of the same comparison. It adds
pretrained embeddings, a leakage-free split, star-rating prediction and robustness tests on
reviews rewritten to flip their sentiment, and it ships a live app.

## The question

In CIE-3, attention helped but every network lost to a bag-of-words model:

| Model (CIE-3, 3 seeds, Kaggle CSV, random split) | Test accuracy |
| --- | --- |
| LSTM | 87.97% |
| BiLSTM | 88.28% |
| BiLSTM-Attention | 89.71% ± 0.19 |
| TF-IDF bigrams + logistic regression | **91.37%** |

So this project asks: **can the LSTM family beat a word-count model on IMDB, and where does
it win?** The CIE-3 report named four likely causes for the gap. Each change below targets one
of them, and every architecture gets every change, so the comparison stays fair.

| Change | What it fixes |
| --- | --- |
| Stanford's original release of the same 50,000 reviews, with the official train/test split | the Kaggle CSV with a random split put reviews of the same movie on both sides |
| Embeddings: from scratch vs GloVe 6B 300d vs word2vec trained on 71,996 IMDB reviews (train + unlabelled) | embeddings learned from scratch, which overfit within 1–3 epochs |
| Keep the first 200 + last 200 tokens instead of the first 400 | 13% of reviews were cut; CIE-3's attention put the most weight on a review's first and last tenth |
| A second output that predicts the 1–10 star rating | positive/negative was the only label |
| Average BiLSTM-Attention with the TF-IDF model (weight chosen on validation) | the two models make different mistakes |
| Test on IMDB reviews edited to flip their label: contrast sets and counterfactual reviews | accuracy alone hides how robust a model is |
| Delete the most-attended words and count how often the prediction flips | whether the attention highlights explain anything |

## Data

- **aclImdb v1.0** (Maas et al., 2011): 25,000 training and 25,000 test reviews, with
  ratings 1–4 negative and 7–10 positive, plus 50,000 unlabelled reviews. Each review's
  star rating comes from its file name, and its movie from `urls_*.txt`. The test movies
  are disjoint from the training movies, except for one IMDB title that appears in both.
- **Validation:** 10% of the training reviews, split **by movie** like the official split.
  That leaves 21,996 reviews for training and 2,513 for validation.
- **Robustness pairs:** 488 contrast-set pairs (Gardner et al., 2020) and 488 counterfactual
  pairs (Kaushik et al., 2020). Both were built mostly from IMDB *training* reviews, so the
  491 training reviews that also appear in a pair are removed before training. Without
  that step, the robustness test would score reviews the models had already seen.

## Models

All three share the CIE-3 design: a 300-d embedding (masked padding) with spatial dropout,
then an encoder, then dropout and two heads, *sentiment* (sigmoid) and *stars* (1–10,
regression).

- **LSTM:** 128 units; the last state at the final real word.
- **BiLSTM:** 128 units each way; both last states, concatenated.
- **BiLSTM-Attention:** every BiLSTM state, pooled by additive attention. It adds 16,512
  weights, under 0.3% of the model, so any gain cannot come from extra capacity.

Training uses Adam (learning rate 1e-3, gradient clipping 1.0) and early stopping on
validation sentiment loss, restoring the best epoch. The **TF-IDF baseline** uses unigrams
and bigrams with logistic regression, with C chosen on validation (C = 8), and reads exactly
the same truncated tokens as the networks.

```mermaid
flowchart LR
  A["aclImdb<br/>25k train · 25k test · 50k unlabelled"] --> P[prepare]
  R["contrast + counterfactual pairs"] --> P
  G["GloVe 6B 300d"] --> P
  P --> T["LSTM · BiLSTM · BiLSTM-Attention<br/>× scratch · GloVe · IMDB word2vec"]
  P --> B["TF-IDF + LogReg"]
  T --> E["evaluate → reports/"]
  B --> E
  E --> H["Hugging Face Hub"]
  H --> S["Static Space<br/>models run in the browser"]
```

## Results

All numbers are on the 25,000 official test reviews, whose movies never appear in training.
They are the mean ± standard deviation over 3 seeds. Validation accuracy picked **GloVe** as
the embedding for the final models.

| Model | Test accuracy (%) | vs TF-IDF (McNemar, 3 seeds) |
| --- | --- | --- |
| LSTM | 88.17 ± 0.82 | |
| BiLSTM | 88.06 ± 0.84 | |
| BiLSTM-Attention | 90.18 ± 0.49 | tied on 2 seeds (p = 0.45, 0.89), lower on 1 |
| TF-IDF + logistic regression | 90.54 | |
| **BiLSTM-Attention + TF-IDF** | **91.38 ± 0.18** | **better on all 3 seeds (p < 0.0001)** |

![Test accuracy by architecture and embedding](reports/figures/accuracy.png)

**1. Pretrained embeddings closed most of the gap.** CIE-3's best network trailed TF-IDF by
1.66 points; now the gap is 0.36 points and not significant on two of three seeds.
Pretrained vectors added 1.7 to 3.5 points to every architecture:

| Architecture | From scratch | GloVe | IMDB word2vec |
| --- | --- | --- | --- |
| LSTM | 84.72 | **88.17** | 87.22 |
| BiLSTM | 86.41 | **88.06** | 87.33 |
| BiLSTM-Attention | 87.21 | 90.18 | **90.46** |

GloVe won on mean validation accuracy across the three architectures. The IMDB word2vec,
trained on only 72,000 reviews, was slightly better for BiLSTM-Attention alone.

**2. Attention is what helps, not reading both ways.** Same as in CIE-3: BiLSTM-Attention
beat the BiLSTM on every seed (+2.1 points, p < 0.0001), while the BiLSTM did not beat the
LSTM on any seed (p = 0.47–0.59).

**3. The networks win on robustness.** On reviews edited to flip their sentiment, TF-IDF
falls from 91.0% to 53.8%, close to a coin flip. BiLSTM-Attention falls from 90.4% to
73.5%, less than half the drop. TF-IDF reacts to which words and word pairs appear, and the
edits often keep those words while changing what surrounds them; a model that reads the review
in order can follow that.

| Model | Original reviews | Edited reviews | Drop | Both of a pair right |
| --- | --- | --- | --- | --- |
| LSTM | 89.3 | 65.3 | 24.1 | 54.9 |
| BiLSTM | 88.9 | 63.5 | 25.3 | 52.7 |
| **BiLSTM-Attention** | 90.4 | **73.5** | **16.9** | **64.2** |
| TF-IDF + LogReg | 91.0 | 53.8 | 37.2 | 45.1 |
| BiLSTM-Attention + TF-IDF | 91.5 | 66.2 | 25.3 | 58.1 |

(976 pairs: 488 contrast-set and 488 counterfactual. The networks are averaged over 3 seeds.)

![Original vs edited accuracy](reports/figures/robustness.png)

**4. The attention weights point at the words that matter.** Deleting the single
most-attended word flips 7.0% of predictions, 10 times as many as a random word (0.7%) and
more than the baseline's strongest word (2.9%). Deleting ten words flips 21.7%, against 1.8%
and 10.3%. (BiLSTM-Attention; test reviews longer than 10 tokens.)

![Attention erasure](reports/figures/erasure.png)

**5. Keeping the ending helps long reviews.** First 200 + last 200 tokens beat the first 400
for every architecture: +0.5 to +0.8 points overall, and +1.4 to +3.3 points on the 3,298
reviews longer than 400 tokens.

| Architecture | First 400 tokens | First 200 + last 200 | On reviews > 400 tokens |
| --- | --- | --- | --- |
| LSTM | 87.62 | 88.17 | 82.31 → 85.11 |
| BiLSTM | 87.22 | 88.06 | 81.20 → 84.45 |
| BiLSTM-Attention | 89.64 | 90.18 | 87.02 → 88.37 |

**6. Star ratings.** BiLSTM-Attention predicts a review's 1–10 rating with a mean absolute
error of 1.39 stars, against 1.78 for the LSTM trained from scratch.

The networks still overfit quickly: the best epoch was 1–2 in almost every run. The full
tables, including accuracy by review length and every McNemar test, are in
[`reports/results.md`](reports/results.md).

## Run it yourself

```bash
git clone https://github.com/rahulrvu-24/imdb-lstm-attention.git
cd imdb-lstm-attention
pip install -e ".[dev,ml]"
python -m imdb_lstm.data download --dest data
python -m imdb_lstm.robustness download --dest data/robustness
python -m imdb_lstm.train all --config configs/default.yaml   # GPU: 36 runs
python -m imdb_lstm.evaluate --config configs/default.yaml    # -> reports/
```

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) has every step, including the two-GPU Kaggle
run, the CPU config, uploading to the Hub and publishing the Space.
`configs/smoke.yaml` checks the whole pipeline in a few minutes. `pytest` runs 77 tests, and
CI runs them on every push.

## The live app

Hugging Face Spaces that run Python now need a paid plan, so the demo is a free **Static
Space**. [`app/web/model.js`](app/web/model.js) is a JavaScript port of the tokenizer, the
truncation, the LSTM/BiLSTM/attention forward pass and the TF-IDF baseline.
`tests/test_web.py` runs it under Node against the Keras models: the tokens are identical,
and P(positive) agrees to within 1e-5 with float32 weights and 5e-3 with the float16 weights
the Space downloads once (about 60 MB). A 400-token review takes up to about 0.3 s per model.

- **Analyse a review:** every model's verdict, P(positive) and predicted stars, with
  BiLSTM-Attention's attention shaded over the words it read.
- **Flip test:** a random contrast or counterfactual pair, showing which models notice the flip.
- **Batch CSV:** score up to 200 rows and download the predictions.

`app/app.py` is a Gradio version of the same app for running locally.

## Repository layout

```text
imdb_lstm/        text.py, data.py, truncate.py, robustness.py, vocab.py, embeddings.py,
                  models.py, baseline.py, train.py, evaluate.py, export.py, inference.py, web.py
app/web/          the browser app (index.html, ui.js, model.js)
app/app.py        Gradio app for local use
configs/          default.yaml (full GPU run), cpu.yaml (reduced run), smoke.yaml
notebooks/        the Kaggle notebook that produced the results
reports/          results.md, CSV tables and figures
tests/            pytest suite (77 tests), run by GitHub Actions
```

## Limitations

- English movie reviews only. The training labels are polar (ratings 1–4 and 7–10), so
  genuinely mixed reviews have no training examples.
- Reviews longer than 400 tokens lose their middle.
- Attention weights show where the model pooled information, not a proof of why it
  decided. The erasure test measures how far they can be trusted.

## References

- Maas, A. et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL.
- Pennington, J., Socher, R., Manning, C. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.
- Mikolov, T. et al. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* NeurIPS.
- Bahdanau, D., Cho, K., Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR.
- Gardner, M. et al. (2020). *Evaluating Models' Local Decision Boundaries via Contrast Sets.* Findings of EMNLP.
- Kaushik, D., Hovy, E., Lipton, Z. (2020). *Learning the Difference that Makes a Difference with Counterfactually-Augmented Data.* ICLR.
- Jain, S., Wallace, B. (2019). *Attention is not Explanation.* NAACL.

## License

MIT