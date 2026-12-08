import os, sys, torch, transformers
import bitsandbytes
from typing import List
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from toolkit import query_model, save_to_jsonl, validate, get_test_val_dataloader
from rag import LoreIndex, rag_prompt
import argparse
set_seed(42)

model_id = "mistralai/Mistral-7B-Instruct-v0.3"
tokenizer = AutoTokenizer.from_pretrained(model_id)


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

model = PeftModel.from_pretrained(model, "/content/drive/MyDrive/warframe_qa/best_adapter")
model.eval()
model.config.use_cache = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_set",  default="val.jsonl")
    parser.add_argument("--source_dir", default="/content/drive/MyDrive/warframe_qa/sources")
    args = parser.parse_args()
    index = LoreIndex(args.source_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plain_loader = get_test_val_dataloader(args.val_set, tokenizer, 1, False)
    rag_loader = get_test_val_dataloader(args.val_set, tokenizer, 1, False, retriever=index)
    lora_acc = validate(model, plain_loader, device, 0)
    results_dir = "/content/drive/MyDrive/warframe_qa"
    save_to_jsonl(f"{results_dir}/val_acc_posttrain_best_adapter.jsonl", [lora_acc])

    with model.disable_adapter():
        base_acc = validate(model, plain_loader, device, 0)
        rag_acc = validate(model, rag_loader, device, 0)

    total = len(plain_loader.dataset)
    summary = []
    for name, accuracy in [
        ("Base Mistral", base_acc),
        ("LoRA", lora_acc),
        ("Base Mistral + RAG", rag_acc),
    ]:
        correct = round(accuracy * total)
        print(f"{name}: {correct}/{total} ({accuracy:.1%})")
        summary.append({"model": name, "correct": correct, "total": total, "accuracy": accuracy})
    save_to_jsonl(f"{results_dir}/validation_comparison.jsonl", summary)

    prompts = [
        "Who is the Lotus in Warframe?",
        "What is the Second Dream Quest in Warframe?",
        "Who are the Tenno in Warframe?",
        "Who are the Sentients in Warframe?",
        "Who are the members of the Hex in Warframe?",
        "Who is Albrecht Entrati in Warframe?",
        "What is the Duviri Paradox in Warframe?",
        "What is Höllvania in Warframe?",
    ]

    held_out_prompts = [
        "Who is Vala Glarios and how is Vala Glarios connected to Parvos Granum?",         
        "What is the Worm Queen like?",                                                    
        "What was Kahl-175's plan to stop the Sentient Condrix?",                  
        "Why did Captain Xeto let the Stalker escape?",                            
        "What did Principal Investigator Kaleen find aboard the Zariman Ten Zero?",
        "Who was the unnamed stranger who visited Duviri before Teshin?",          
        "What happened to the rainbow eels of Lake Verula in Duviri?",             
        "What secrets did Excalibur Umbra's memories hold?",                       
    ]


    # --- Model Final Test --- #

    results = [{"question": prompt, "answer": query_model(model, tokenizer, prompt)} for prompt in prompts]

    _results = [{"question": prompt, "answer": query_model(model, tokenizer, prompt)} for prompt in held_out_prompts]

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/human_eval_posttrain_not_held_out.jsonl", results)

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/human_eval_posttrain_held_out.jsonl", _results)

    with model.disable_adapter():
        for row in _results:
            chunks = index.retrieve(row["question"])
            row["retrieved_chunks"] = chunks
            row["rag_answer"] = query_model(model, tokenizer, rag_prompt(row["question"], chunks))

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/rag_comparison.jsonl", _results)

if __name__ == "__main__":
    main()
