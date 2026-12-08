# ESE 577 Final Project: Finetuning Mistral-7B on Warframe Lore

Our final project for ESE 577 (Fall 2026). We finetuned **Mistral-7B-Instruct-v0.3** to answer questions about the lore of the video game *Warframe*, using **LoRA** on a **4-bit quantized** model so that it trains on a free Google Colab GPU. We also compared finetuning with **retrieval-augmented generation (RAG)**.

## What we did

- Generated 302 question–answer pairs about Warframe lore and split them into training, test and validation sets.
- Finetuned the model with LoRA and tested five training setups (baseline, higher dropout, 20 epochs, 2 epochs and a cosine learning-rate schedule).
- Evaluated the model before and after training with multiple-choice questions and by reading its answers to open questions.
- Compared three models on the same questions: the base model, the finetuned (LoRA) model, and the base model with RAG.

## Results

Validation accuracy went from **56.5%** before training to a best of **71.7%** after training. In every run it peaked after 2 epochs, which suggests the model overfits with more training. The finetuned model answers in the context of the game, but many of its answers are still wrong. See the report for details.

## RAG

`rag.py` splits the lore source files into paragraphs (shorter pieces if a paragraph is too long), embeds them with `all-MiniLM-L6-v2`, and retrieves the three passages most similar to each question. The base model is then asked to answer using only those passages.

## Files

- `run.py`: trains the model and evaluates it before and during training
- `test.py`: evaluates the best saved model
- `test_rag.py`: compares the base model, the LoRA model and the base model with RAG
- `rag.py`: retrieval for RAG
- `toolkit.py`, `dataset.py`: data loading, training and evaluation code
- `train.jsonl`, `val.jsonl`, `test.jsonl`: the datasets
- `report/`: the final report

`test_rag.py` saves its results to Google Drive:
- `validation_comparison.jsonl`: validation accuracy of the three models
- `rag_comparison.jsonl`: LoRA and RAG answers to the held-out questions, with the retrieved passages

## Running it

On Google Colab with a GPU. The scripts save their results to Google Drive (`/content/drive/MyDrive/warframe_qa/`), so mount Drive first:

```python
from google.colab import drive
drive.mount("/content/drive")
```

For RAG, put the lore source files (UTF-8 `.txt` or `.md`) in `My Drive/warframe_qa/sources/`.

Then install the dependencies and run the scripts:

```
pip install transformers peft bitsandbytes accelerate matplotlib sentence-transformers
python run.py        # training (skip if best_adapter/ is already in Drive)
python test.py       # evaluation only
python test_rag.py   # evaluation and RAG comparison
```

You need a Hugging Face token (saved as a Colab secret named `HF_TOKEN`) with access to Mistral-7B-Instruct-v0.3.