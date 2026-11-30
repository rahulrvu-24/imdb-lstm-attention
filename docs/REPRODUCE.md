# Reproducing the results

Everything runs from the command line; the Kaggle notebook only calls these commands.

## 1. Install

```bash
git clone https://github.com/rahulrvu-24/imdb-lstm-attention.git
cd imdb-lstm-attention
pip install -e ".[dev,ml]"
```

## 2. Data

```bash
python -m imdb_lstm.data download --dest data            # aclImdb, about 84 MB
python -m imdb_lstm.data check --root data/aclImdb       # 25000 / 25000 / 50000
python -m imdb_lstm.robustness download --dest data/robustness
python -m imdb_lstm.robustness check --dir data/robustness --root data/aclImdb
```

## 3. Train

`configs/smoke.yaml` checks the whole pipeline in a few minutes. `configs/default.yaml`
is the full experiment: 27 runs (3 architectures x 3 embeddings x 3 seeds, head+tail
truncation) plus 9 runs of the truncation ablation.

```bash
python -m imdb_lstm.train prepare --config configs/default.yaml
# one GPU:
python -m imdb_lstm.train run --config configs/default.yaml
# two GPUs (Kaggle T4 x2): one shard per GPU
CUDA_VISIBLE_DEVICES=0 python -m imdb_lstm.train run --config configs/default.yaml --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python -m imdb_lstm.train run --config configs/default.yaml --shard 1/2 &
wait
```

Finished runs are skipped, so the same command resumes an interrupted session.
GloVe comes from `glove.6B.300d.txt` under `/kaggle/input` if one is attached,
otherwise from gensim's downloader (about 376 MB).

## 4. Evaluate and export

```bash
python -m imdb_lstm.evaluate --config configs/default.yaml        # -> reports/
python -m imdb_lstm.export --config configs/default.yaml --dest artifacts \
    --push <hf-user>/imdb-lstm-attention                          # needs HF_TOKEN
```

## 5. Publish the browser app (free Static Space)

Hugging Face Spaces that run Python need a paid plan, so the public demo runs the
models in the browser: `app/web` is a JavaScript port of the inference code, checked
against Keras by `tests/test_web.py`.

```bash
python -m imdb_lstm.web --from-hub <hf-user>/imdb-lstm-attention --dest space \
    --push-space <hf-user>/imdb-lstm-attention                    # needs HF_TOKEN
```

To preview it locally: `python -m http.server -d space 8000`, then open
http://localhost:8000.

## 6. Run the Gradio app locally (optional)

```bash
pip install gradio
python app/app.py --artifacts artifacts
```
