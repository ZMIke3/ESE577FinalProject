# ESE 577 Final Project (Fall 2026): Finetuning an LLM on a Niche Domain

This repository contains our final project for **ESE 577**. The goal of the project was to take an open-source large language model, finetune it on a domain it knows little about, and evaluate whether it learned anything, using **parameter-efficient finetuning (LoRA)** on a **4-bit quantized** model so that everything runs on a free Google Colab GPU.

**Team:** _add names here_

## Our project at a glance

| | |
|---|---|
| **Base model** | Mistral-7B-Instruct-v0.3 |
| **Domain** | Lore of the video game *Warframe*, with a focus on story content released after the model's training data |
| **Task** | Question-answering chatbot |
| **Method** | LoRA (r = 8) on a 4-bit NF4 quantized model, custom PyTorch training loop |
| **Data** | 302 question–answer pairs (211 train / 45 test / 46 validation) |
| **Evaluation** | Multiple-choice validation accuracy + human evaluation before and after training |

## How we addressed each part of the assignment

### 1. Data processing
- We generated 302 question–answer pairs about Warframe lore with Claude, based on the Warframe Wiki.
- We split them 70/15/15 into training, test and validation sets, and converted the validation set into four-option multiple-choice questions.
- Each pair is formatted with Mistral's chat template (`<s>[INST] question [/INST] answer</s>`), and the question tokens are masked out so the loss only covers the answer.

### 2. Finetuning with LoRA and quantization
- The model is loaded in 4-bit (NF4, double quantization) with `bitsandbytes` and prepared with PEFT's `prepare_model_for_kbit_training`.
- LoRA adapters are added to the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), so only about 0.09% of the parameters are trained.
- Training uses our own PyTorch loop with a `Dataset`/`DataLoader`, AdamW (lr 1e-4), batch size 4 and seed 42. The adapter with the best validation accuracy is saved.

### 3. Human evaluation
- We asked the model 16 open questions (8 on topics partly covered in training, 8 from the held-out test set) before and after training, and compared its answers with reference answers.

### 4. Numerical evaluation
- Validation accuracy on the 46 multiple-choice questions, measured before training (epoch 0) and after every epoch.
- The model's answer is the letter (A–D) with the highest next-token score.

### 5. Experiments
We ran five experiments, changing one setting at a time:

| Exp. | Change | Best validation accuracy |
|---|---|---|
| 1 | Baseline (10 epochs) | 69.6% |
| 2 | LoRA dropout 0.1 | 69.6% (73.9% when the best adapter was reloaded) |
| 3 | 20 epochs | 69.6% |
| 4 | 2 epochs | 69.6% |
| 5 | Cosine learning-rate schedule | 71.7% |

The base model scored 56.5% before training. In every run, validation accuracy peaked at epoch 2 while training loss kept falling, which points to overfitting. Human evaluation showed the finetuned model answers in the context of the game, but many answers are still factually wrong. The full analysis is in the report.

## Deliverables

- **Code:** `run.py`, `test.py`, `toolkit.py`, `dataset.py`
- **Data:** `train.jsonl`, `val.jsonl`, `test.jsonl`
- **Report:** written in the course's NeurIPS LaTeX template (see `report/`)

## Running the code

On Google Colab with a GPU runtime:

```
pip install transformers peft bitsandbytes accelerate matplotlib
python run.py --epochs 10 --batch_size 4 --lr 1e-4   # baseline evaluation + training
python test.py                                       # evaluate the best saved adapter
```

You need to accept the model terms on Hugging Face and add your access token as a Colab secret named `HF_TOKEN`. Results are saved to Google Drive under `warframe_qa/`.

## Acknowledgments

Claude (Anthropic) was used to generate the dataset and the multiple-choice validation set, and was consulted for discussion and debugging during the project, in line with the course's collaboration policy.