"""Generate blind, reference-based review packets for saved LoRA adapters."""

import argparse
import json
from pathlib import Path
from random import SystemRandom
from uuid import uuid4

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_MAX_NEW_TOKENS = 96


def load_quantized_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map={"": torch.cuda.current_device()},
        use_kernels=False,
    )
    return model, tokenizer


@torch.inference_mode()
def generate_answers(model, tokenizer, questions, max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    if not questions:
        raise ValueError("At least one open-ended question is required.")
    model.eval()
    chats = [[{"role": "user", "content": row["question"]}] for row in questions]
    prompts = tokenizer.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    original_pad_token = tokenizer.pad_token
    tokenizer.pad_token = tokenizer.eos_token
    try:
        batch = tokenizer(
            prompts, add_special_tokens=False, padding=True, padding_side="left",
            return_attention_mask=True, return_tensors="pt",
        )
    finally:
        tokenizer.pad_token = original_pad_token
    batch = batch.to(model.get_input_embeddings().weight.device)
    completions = model.generate(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False,
        use_cache=True,
        max_new_tokens=max_new_tokens,
    )
    generated_tokens = completions[:, batch.input_ids.shape[1]:]
    answers = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
    return [answer.strip() for answer in answers]


def generate_checkpoint_answers(model, tokenizer, questions, checkpoints, active_checkpoint):
    """Review the base model and named checkpoints, reusing the currently active adapter."""
    if active_checkpoint not in checkpoints or "base" in checkpoints:
        raise ValueError("The checkpoints must include the active checkpoint and reserve 'base' for the baseline.")
    active_adapter = model.active_adapter
    temporary_adapter = "review"
    while temporary_adapter in model.peft_config or temporary_adapter in checkpoints:
        temporary_adapter += "_"

    with model.disable_adapter():
        answers = {"base": generate_answers(model, tokenizer, questions)}
    for name, path in checkpoints.items():
        try:
            if name != active_checkpoint:
                model.load_adapter(path, adapter_name=temporary_adapter)
                model.set_adapter(temporary_adapter)
            answers[name] = generate_answers(model, tokenizer, questions)
        finally:
            if temporary_adapter in model.peft_config:
                model.set_adapter(active_adapter)
                model.delete_adapter(temporary_adapter)
    return answers


def available_review_paths(output_dir):
    review_path = output_dir / "open_ended_blind.jsonl"
    key_path = output_dir / "open_ended_key.json"
    if review_path.exists() or key_path.exists():
        raise FileExistsError(f"An open-ended review already exists in {output_dir}.")
    return review_path, key_path


def write_blind_review(output_dir, questions, answers_by_model):
    if not questions or not answers_by_model:
        raise ValueError("A review needs at least one question and one model.")
    review_path, key_path = available_review_paths(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    key = {}
    for model_name, answers in answers_by_model.items():
        for row, answer in zip(questions, answers, strict=True):
            response_id = uuid4().hex
            key[response_id] = model_name
            rows.append({
                "response_id": response_id,
                "question_id": row["id"],
                "question": row["question"],
                "response": answer,
                "reference_answer": row["reference_answer"],
                "required_facts": row["required_facts"],
            })
    SystemRandom().shuffle(rows)
    review_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    return review_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--questions", type=Path, default=Path("data/recall_validation.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    adapters = {}
    for entry in args.adapter:
        name, separator, path = entry.partition("=")
        if not separator or not name or not path or name == "base" or name in adapters:
            parser.error(f"Expected a unique adapter name and directory as NAME=PATH, got {entry!r}.")
        directory = Path(path)
        if not (directory / "adapter_config.json").is_file():
            parser.error(f"No adapter_config.json in {directory}.")
        adapters[name] = directory
    try:
        available_review_paths(args.output_dir)
    except FileExistsError as exc:
        parser.error(str(exc))
    if not torch.cuda.is_available():
        parser.error("Open-ended generation requires a CUDA-enabled environment.")
    with args.questions.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    questions = [row for row in rows if row["format"] == "open_ended"]
    if not questions:
        parser.error(f"No open-ended questions in {args.questions}.")

    model, tokenizer = load_quantized_model(args.model)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    active_checkpoint = next(iter(adapters))
    model = PeftModel.from_pretrained(model, adapters[active_checkpoint])
    answers = generate_checkpoint_answers(model, tokenizer, questions, adapters, active_checkpoint)
    review_path = write_blind_review(args.output_dir, questions, answers)
    print(f"Generated {len(questions) * len(answers)} anonymous answers in {review_path}.")


if __name__ == "__main__":
    main()
