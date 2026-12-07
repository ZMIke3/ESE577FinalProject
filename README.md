# ESE 577 Final Project: Finetuning Mistral-7B on Warframe Lore

Our final project for ESE 577 (Fall 2026). We finetuned **Mistral-7B-Instruct-v0.3** to answer questions about the lore of the video game *Warframe*, using **LoRA** on a **4-bit quantized** model so that it trains on a free Google Colab GPU.

## What we did

- Generated 302 question–answer pairs about Warframe lore and split them into training, test and validation sets.
- Finetuned the model with LoRA and tested five training setups (baseline, higher dropout, 20 epochs, 2 epochs and a cosine learning-rate schedule).
- Evaluated the model before and after training with multiple-choice questions and by reading its answers to open questions.

## Results

Validation accuracy went from **56.5%** before training to a best of **71.7%** after training. In every run it peaked after 2 epochs, which suggests the model overfits with more training. The finetuned model answers in the context of the game, but many of its answers are still wrong. See the report for details.

## Files

- `run.py`: trains the model and evaluates it before and during training
- `test.py`: evaluates the best saved model
- `toolkit.py`, `dataset.py`: data loading, training and evaluation code
- `train.jsonl`, `val.jsonl`, `test.jsonl`: the datasets
- `report/`: the final report

## Running it

On Google Colab with a GPU. The scripts save their results to Google Drive (`/content/drive/MyDrive/warframe_qa/`), so mount Drive first:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then install the dependencies and run the scripts:

```
pip install transformers peft bitsandbytes accelerate matplotlib
python run.py
python test.py
```

You need a Hugging Face token (saved as a Colab secret named `HF_TOKEN`) with access to Mistral-7B-Instruct-v0.3.