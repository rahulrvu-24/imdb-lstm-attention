"""Gradio app for the Hugging Face Space: LSTM vs BiLSTM vs BiLSTM-Attention on IMDB.

Local run (after `python -m imdb_lstm.export`):
    python app/app.py --artifacts artifacts
On the Space, the models are downloaded from the Hub repo named in MODEL_REPO.
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile

import gradio as gr
import pandas as pd

from imdb_lstm.inference import NAMES, Predictor, highlight_html

MODEL_REPO = os.environ.get("MODEL_REPO", "rahulk05/imdb-lstm-attention")
GITHUB = "https://github.com/rahulrvu-24/imdb-lstm-attention"
EXAMPLES = [
    "I expected to hate this film, but by the end it had completely won me over.",
    "The cast is great and the trailer looked brilliant, yet the film itself is a dull, "
    "lifeless mess.",
    "Not the worst thing I've seen this year, but definitely not good either.",
    "A quiet, beautifully acted drama. The ending stayed with me for days.",
]


def load_predictor(artifacts: str | None) -> Predictor:
    return Predictor(artifacts) if artifacts else Predictor.from_hub(MODEL_REPO)


def verdict_table(verdicts: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Model": v["model"],
        "Verdict": v["label"],
        "P(positive)": round(v["p_positive"], 3),
        "Stars (1-10)": "" if v["stars"] is None else round(v["stars"], 1),
    } for v in verdicts])


def build_demo(predictor: Predictor) -> gr.Blocks:
    headline = {h["model"]: h["test_acc"] for h in predictor.config.get("headline", [])}
    acc_line = " · ".join(f"{NAMES.get(k, k)} {v:.2f}%" for k, v in headline.items())

    def analyse(text):
        if not text or not text.strip():
            raise gr.Error("Paste a review first.")
        res = predictor.analyse(text)
        note = (f"The review has {res['n_tokens']} tokens; the models read the first and last "
                f"{predictor.max_len // 2}." if res["truncated"] else "")
        return verdict_table(res["verdicts"]), highlight_html(res["tokens"], res["attention"]), note

    def flip_pair():
        if not predictor.examples:
            raise gr.Error("No example pairs were exported.")
        pair = random.choice(predictor.examples)
        frame = predictor.predict([pair["original_text"], pair["edited_text"]])
        truth = ["positive" if pair["original_label"] else "negative",
                 "positive" if pair["edited_label"] else "negative"]
        rows = []
        for key in ("lstm", "bilstm", "bilstm_attention", "tfidf", "ensemble"):
            if f"{key}_p" not in frame:
                continue
            labels = ["positive" if p >= 0.5 else "negative" for p in frame[f"{key}_p"]]
            rows.append({"Model": NAMES[key], "Original": labels[0], "Edited": labels[1],
                         "Both right": "yes" if labels == truth else "no"})
        header = (f"**Original ({truth[0]}):** {pair['original_text']}\n\n"
                  f"**Edited ({truth[1]}):** {pair['edited_text']}")
        return header, pd.DataFrame(rows)

    def batch(file):
        if file is None:
            raise gr.Error("Upload a CSV file with a 'text' column.")
        df = pd.read_csv(file.name if hasattr(file, "name") else file)
        if "text" not in df.columns:
            raise gr.Error("The CSV needs a column named 'text'.")
        df = df.head(2000)
        preds = predictor.predict(df["text"].fillna("").astype(str).tolist())
        out = pd.concat([df.reset_index(drop=True), preds.round(4)], axis=1)
        path = os.path.join(tempfile.mkdtemp(), "predictions.csv")
        out.to_csv(path, index=False)
        return out.head(20), path

    with gr.Blocks(title="IMDB: LSTM vs BiLSTM vs BiLSTM-Attention") as demo:
        gr.Markdown(
            "# IMDB sentiment: LSTM vs BiLSTM vs BiLSTM-Attention\n"
            f"Test accuracy on 25,000 IMDB reviews of unseen movies: {acc_line}. "
            f"[Code and report]({GITHUB})")
        with gr.Tab("Analyse a review"):
            text = gr.Textbox(label="Movie review", lines=6, placeholder="Paste a review…")
            go = gr.Button("Analyse", variant="primary")
            table = gr.Dataframe(label="Verdicts", interactive=False)
            gr.Markdown("**Where BiLSTM-Attention looked** (green = more than its fair share "
                        "of attention):")
            shaded = gr.HTML()
            note = gr.Markdown()
            gr.Examples(EXAMPLES, inputs=text)
            go.click(analyse, text, [table, shaded, note])
        with gr.Tab("Flip test"):
            gr.Markdown("Pairs from the IMDB contrast sets and counterfactual reviews: the same "
                        "review, edited just enough to flip its sentiment. Which models notice?")
            pair_btn = gr.Button("Show a random pair", variant="primary")
            pair_text = gr.Markdown()
            pair_table = gr.Dataframe(interactive=False)
            pair_btn.click(flip_pair, None, [pair_text, pair_table])
        with gr.Tab("Batch CSV"):
            gr.Markdown("Upload a CSV with a `text` column (up to 2,000 rows).")
            upload = gr.File(file_types=[".csv"], label="CSV file")
            run = gr.Button("Predict", variant="primary")
            preview = gr.Dataframe(label="First 20 rows", interactive=False)
            download = gr.File(label="Predictions")
            run.click(batch, upload, [preview, download])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default=None, help="local export folder")
    parser.add_argument("--port", type=int, default=None)
    args, _ = parser.parse_known_args()
    build_demo(load_predictor(args.artifacts)).launch(server_port=args.port)


if __name__ == "__main__":
    main()
