# Warframe Lore Chatbot: Finetuning Mistral-7B with LoRA + 4-bit Quantization

ESE 577 Final Project (Fall 2026), Finetuning a Domain-Specific Chatbot

> **Status:** The notebook runs end to end. Held-out accuracy is tracked at baseline and after each epoch.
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

1. Use a Python environment with access to an NVIDIA GPU. The requirements file selects CUDA 12.8 PyTorch on x86-64 Windows and accepts compatible PyTorch installations on other runtimes.
2. From the repository root, install the notebook dependencies and the Jupyter kernel.

   ```sh
   python -m pip install -r requirements.txt
   ```

3. Open the notebook with that kernel and run from the repository root so it can import the evaluation script and read the files under `data/`. In Colab, put the repo files in the working directory of a GPU runtime.
4. Run all cells in order. Restart the kernel for a fresh run. Each run writes metrics and epoch adapters to a new directory under `artifacts/warframe-lora/`. To use a custom path, set `WARFRAME_OUTPUT_DIR` to a directory that does not exist yet.

### Compare datasets at a fixed step budget

Use `WARFRAME_TRAIN_FILE` to select `data/train.jsonl` or `data/train_expanded.jsonl`. Set `WARFRAME_MAX_STEPS=104` for both runs so each gets 104 optimizer updates. Set the variables before starting each fresh kernel.

The notebook evaluates the original topic holdout and the recall questions separately. Each set reports accuracy with its original option order and by pooling scores across four cyclic option orders. Recall also reports separate scores for questions whose linked training rows were seen or unseen at that checkpoint. The baseline runs with the prepared model and the adapter disabled.

### Review open-ended answers

The notebook generates greedy answers to the eight open-ended recall questions for the base model and each saved epoch with the same 96-token limit. It writes `open_ended_blind.jsonl` with shuffled anonymous answers, references, and factual rubrics. Keep `open_ended_key.json` separate until grading is complete.

To review adapters from earlier runs together, pass their checkpoint directories to the generator.

```sh
python open_ended_eval.py --output-dir evaluation/new_review --adapter original=path/to/epoch-1 --adapter expanded=path/to/another/epoch-1
```

Grade each expected fact as `correct`, `missing`, or `contradicted` and record a reason. Flag extra unsupported factual claims separately. In the judgments JSONL, each row contains the same `response_id`, a `facts` array of objects with `status` and `reason` in rubric order, and an `unsupported_claims` array. Ask a teammate to audit the judgments before unblinding. Aggregate the results once judgments are finalized.

```sh
python score_open_ended.py evaluation/new_review/open_ended_blind.jsonl evaluation/new_review/open_ended_judgments.jsonl evaluation/new_review/open_ended_key.json --output evaluation/new_review/open_ended_summary.json
```

The pilot in `evaluation/open_ended_v1/` compares the base model, the original dataset at 104 updates, and the expanded dataset at 104 and 261 updates. Two AI graders reviewed the anonymous answers before aggregation. The judgments and per-question summary are available for a teammate audit.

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
| Generation | Up to 96 new tokens, greedy decoding |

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

**3. Training and numerical evaluation**
- The original training file contains 104 source-linked Q&As. The expanded file preserves those rows and adds 157 more.
- The evaluations use 24 questions on held-out topics and a 40-question recall set, with 32 multiple-choice items and eight open-ended prompts.
- The tokenizer renders prompts and answers from each row. Training masks the prompt tokens and updates only the LoRA weights.
- The evaluation scores the four candidate answer letters on the base model and at the end of each epoch. Per-question scores and adapter checkpoints are saved locally.

---

## Still to do

- [ ] Include the group's own non-sensitive source material and describe how the dataset was made.
- [ ] Review the saved open-ended responses against their factual rubrics.
- [ ] Plot validation accuracy and training loss for the report.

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

---

## Repository structure

```
.
├── ESE_577_Project.ipynb   # Model loading, training, and evaluation
├── open_ended_eval.py      # Generate blind answers from adapter checkpoints
├── score_open_ended.py     # Score the completed rubric judgments
├── evaluation/open_ended_v1/  # Saved pilot answers, judgments, key, and scores
├── requirements.txt
├── data/
│   ├── train.jsonl
│   ├── train_expanded.jsonl
│   ├── validation.jsonl
│   └── recall_validation.jsonl
└── README.md
```

_Notebook runs write to `artifacts/` by default._

---

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023)
- Jiang et al., *Mistral 7B* (2023)
- [Hugging Face PEFT blog post](https://huggingface.co/blog/peft)
- [Hugging Face smol-course, Unit 1](https://huggingface.co/learn/smol-course/en/unit1/3a)
- [Local Mistral 7B quick start guide (Medium)](https://medium.com/@vadimkorotkikh/local-mistral-7b-quick-start-guide-c6d8326f494f)

_AI assistance: Claude (Anthropic) was used for discussion and debugging help, in line with the course collaboration policy._
