# Warframe Lore Chatbot: Finetuning Mistral-7B with LoRA + 4-bit Quantization

ESE 577 Final Project (Fall 2026), Finetuning a Domain-Specific Chatbot

> **Status:** In progress. Baseline evaluation and LoRA setup work. The training loop is still being debugged.
> **Final report due:** Monday, December 7, 2026, 11:59 pm

**Group members:** _TODO: add names_

---

## Overview

The goal of this project is to specialize an open-source large language model on a niche domain that it has likely seen little of during pretraining. We use parameter-efficient finetuning (PEFT): we load **Mistral-7B-Instruct** in **4-bit precision** (quantization) and train small **low-rank adapters (LoRA)** on top of the frozen weights. This makes finetuning a 7-billion-parameter model possible on the free tier of Google Colab (one T4 GPU).

### Domain: Warframe lore

We chose the lore of the video game *Warframe*, with a focus on story content released **after Mistral's training data** (late 2023):

- *Whispers in the Walls* (Dec 2023): Albrecht Entrati, the Murmur, Sanctum Anatomica
- *Warframe: 1999* (Dec 2024): Höllvania, the Hex, the Protoframes, the Scaldra and Techrot

Older lore (the Lotus, *The Second Dream*, the Tenno, the Sentients) is also included as a reference point. The base model knows some of it, which lets us compare "partly known" and "unseen" content.

### Approach: question-answer chatbot

We use the **instruct** model and train on question-answer pairs in Mistral's chat format:

```
<s>[INST] Who are the members of the Hex in Warframe?[/INST] The Hex are a team of six Protoframes ...</s>
```

The pairs are built with `tokenizer.apply_chat_template`, so the training text exactly matches the prompt format used at evaluation time.

---

## Setup

Runs in Google Colab on a **T4 GPU** (Runtime → Change runtime type → T4 GPU).

1. Accept the model's terms on Hugging Face (the Mistral repos are gated).
2. Create a Hugging Face access token. In Colab, click the 🔑 **Secrets** icon in the left sidebar, add a secret named `HF_TOKEN` with the token as its value, and turn on notebook access.
   **Never paste the token into the notebook or commit it to this repo.**
3. Install the dependencies:
   ```
   pip install "bitsandbytes>=0.46.1" accelerate transformers peft langchain-huggingface
   ```
   Restart the session once after installing.
4. Run `ESE_577_Project.ipynb` from top to bottom. The LoRA cell must only run **once** per session (see Known issues).

### Main libraries

| Library | Purpose |
|---|---|
| `transformers` | Model, tokenizer, chat template, generation pipeline |
| `bitsandbytes` | 4-bit NF4 quantization |
| `peft` | LoRA adapters |
| `langchain-huggingface` | `ChatHuggingFace` wrapper used for chatting with the model |

---

## Current configuration

| Setting | Value |
|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.3` _(see open question below)_ |
| Quantization | 4-bit NF4, double quantization, float16 compute dtype |
| LoRA rank (d′) | `r = 8` |
| LoRA alpha / dropout | `16` / `0.05` |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention projections) |
| Trainable parameters | **6,815,744 of 7,254,839,296 (0.094%)** |
| Loss | Next-token NLL, computed on **answer tokens only** (prompt tokens masked with `-100`) |
| Generation | `max_new_tokens=256`, `repetition_penalty=1.1`, greedy decoding |

---

## Progress

### ✅ Done

**1. Model loading with quantization**
- Mistral-7B-Instruct loads in 4-bit on a free Colab T4.
- The chat template has been checked: `<s>[INST] question[/INST]`.

**2. Human evaluation of the base model (baseline)**
We asked the untuned model 8 questions in the instruct format. Main findings:

| Question | Base model behaviour |
|---|---|
| Who is the Lotus? | Partly right (the Tenno's guide) but wrongly calls her "the Operator"; no mention of Natah / Sentient origin |
| What is The Second Dream? | Mostly invented: wrong prerequisites, made-up "Y harbingers", says it introduces Harrow and Chroma |
| Who are the Tenno? | Mix of correct and invented details ("Orokin Prime", "Ostron Translator") |
| Who are the Sentients? | Wrong origin and invented enemy types ("Grineer Robo-Gangers") |
| Members of the Hex? (1999) | **Completely wrong:** lists Harrow, Limbo, Nekros, Mesa instead of the Protoframes |
| Who is Albrecht Entrati? | Wrong: describes him as leader of a trading "Entrati Syndicate" |
| What is the Duviri Paradox? | Wrong: invents a Nef Anyo plot and "Nexus Missions" |
| What is Höllvania? (1999) | Says it doesn't exist in Warframe |

**Takeaway:** The base model is confident but unreliable on older lore, and it either hallucinates or admits it doesn't know post-2023 content. This confirms that the domain is a good fit for the project.

**3. Data formatting and tokenization (small test set)**
- 8 hand-written Q&A pairs, one for each baseline question.
- Converted to chat format with `apply_chat_template`.
- Tokenized, with label masking so the loss only counts the answer:
  `labels = [-100] * len(prompt_tokens) + full_tokens[len(prompt_tokens):]`

**4. LoRA adapter**
- `LoraConfig` created and applied with `get_peft_model`; trainable parameters checked (0.094%).

### 🔧 In progress: training loop

The loop in the notebook does not run yet. Known bugs:

- [ ] **`ValueError: expected sequence of length 139 at dim 1 (got 150)`**: `torch.tensor(tk["attention_mask"])` tries to turn *all* examples (which have different lengths) into one tensor. Select the single example first, then convert: `torch.tensor(tk["attention_mask"][i])`.
- [ ] `labels_tokens[i]` is a Python list, so `.unsqueeze` fails. Convert it with `torch.tensor(...)` first.
- [ ] `model_peft(example, labels)` passes `labels` as the second **positional** argument, which is `attention_mask`. Use keyword arguments: `model_peft(input_ids=..., attention_mask=..., labels=...)`.
- [ ] Use `outputs.loss` directly. Hugging Face already computes the shifted cross-entropy, so the separate `nn.CrossEntropyLoss` isn't needed. Also fix the typo `loss.backwards()` → `.backward()`.
- [ ] Learning rate `0.01` is far too high for LoRA. Use about `2e-4`.
- [ ] The optimizer should only receive trainable parameters: `[p for p in model_peft.parameters() if p.requires_grad]`.
- [ ] Call `prepare_model_for_kbit_training(model)` before `get_peft_model` (it's imported but never called), and set `model.config.use_cache = False` during training.
- [ ] Print the average loss per epoch, and check that it decreases on the small set (overfitting is expected and is the sanity check).
- [ ] After training: switch to `model.eval()` and `use_cache = True`, ask the same 8 questions again, and compare with the baseline.

---

## Still to do

### Data processing (full dataset)
- [ ] Collect source text for the domain: wiki pages, transcribed quest dialogue, and **our own data** (notes, build guides, clan Discord with permission). The spec requires including some of our own private data.
- [ ] Split the text into self-contained paragraphs.
- [ ] Generate **at least 100 Q&A pairs**: by hand, synthetically with Gemini 2.5 Flash (one insightful Q&A per paragraph), or a mix. Record which method was used and its pros and cons for the report.
- [ ] Build a **validation set** of multiple-choice questions from **different paragraphs** than the training set, so there's no overlap.
- [ ] Save the datasets to files (e.g. JSONL) so they don't need to be regenerated.

### Finetuning
- [ ] Generalize the training loop to the full dataset (shuffling; optionally batching with padding and `-100` on pad labels).
- [ ] Train for around 10 epochs, and save LoRA adapter checkpoints to Google Drive (Colab sessions time out).
- [ ] Optional experiment: compare attention-only target modules with `"all-linear"`, or different values of `r`.

### Numerical evaluation
- [ ] Write an MCQ evaluation function: prompt with the question and options A–D, parse the model's answer into a class, and compute accuracy.
- [ ] Run it **before training** (baseline), then every few epochs during training.
- [ ] Plot validation accuracy (and training loss) against epoch for the report.
- [ ] Ideas noted so far: F1 / answer-overlap scores, probability assigned to the correct answer.

### Human evaluation (after training)
- [ ] Chat with the finetuned model on training and **held-out** questions.
- [ ] Compare side by side with the baseline table above; note remaining hallucinations and ideas for improvement.

### Extra credit: RAG
- [ ] Chunk the source text, embed it with `all-MiniLM-L6-v2` (sentence-transformers), and cache the embeddings to a file.
- [ ] Retrieve the top-3 chunks by cosine similarity and prepend them to the prompt for the **base** model.
- [ ] Compare against the LoRA model on the same validation set: accuracy, style, hallucination.

### Report and submission
- [ ] 4–8 page report using the course LaTeX template: Abstract, Introduction, Method, Results, References.
- [ ] List collaborators from other groups and **credit any AI assistants used**.
- [ ] Submit one `.zip` to Gradescope with the code folder (notebook plus any data-processing/plotting scripts) and the report PDF.

---

## Open questions and known issues

- **Model version:** the spec lists Mistral-7B v0.1, Instruct-v0.1 and Instruct-v0.2; other models must be proposed. We currently use **Instruct-v0.3**. Either confirm with the instructor or switch to `Mistral-7B-Instruct-v0.2` (the code change is one line).
- **PEFT applied twice:** the notebook showed `You are trying to modify a model with PEFT for a second time`, from rerunning the LoRA cell. Restart the runtime and run the cells top to bottom once.
- **Upgrading torch:** the `%pip install -U torch torchvision torchaudio` cell can break Colab's CUDA setup. Remove it unless it's needed.
- **Fact-checking:** the hand-written answers should be checked against the source material before they're used as ground truth.

---

## Repository structure

```
.
├── ESE_577_Project.ipynb   # Main Colab notebook: loading, baseline eval, LoRA, training
└── README.md
```

_Planned: `data/` (source text, train/val JSONL), `scripts/` (data processing, Q&A generation, plotting), `report/`._

---

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023)
- Jiang et al., *Mistral 7B* (2023)
- [Hugging Face PEFT blog post](https://huggingface.co/blog/peft)
- [Hugging Face smol-course, Unit 1](https://huggingface.co/learn/smol-course/en/unit1/3a)
- [Local Mistral 7B quick start guide (Medium)](https://medium.com/@vadimkorotkikh/local-mistral-7b-quick-start-guide-c6d8326f494f)

_AI assistance: Claude (Anthropic) was used for discussion and debugging help, in line with the course collaboration policy._
