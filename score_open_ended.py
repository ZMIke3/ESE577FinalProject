"""Validate blinded open-ended judgments and aggregate scores by model."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


FACT_STATUSES = {"correct", "missing", "contradicted"}


def unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key {name!r}")
        result[name] = value
    return result


def read_records(path):
    records = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            row = json.loads(line, object_pairs_hook=unique_object)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{location}: expected a JSON object")
        response_id = require_text(row.get("response_id"), f"{location} response_id")
        if response_id in records:
            raise ValueError(f"{location}: duplicate response_id {response_id!r}")
        records[response_id] = row
    if not records:
        raise ValueError(f"{path}: expected at least one record")
    return records


def require_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: expected a nonempty string")
    return value


def require_same_ids(expected, observed, label):
    missing = set(expected).difference(observed)
    unexpected = set(observed).difference(expected)
    if missing or unexpected:
        raise ValueError(f"{label}: missing IDs {sorted(missing)}, unexpected IDs {sorted(unexpected)}")


def validate_judgment(response_id, required_facts, judgment):
    facts = judgment.get("facts")
    if not isinstance(facts, list) or len(facts) != len(required_facts):
        raise ValueError(f"{response_id}: expected {len(required_facts)} fact judgments")
    fact_reviews = []
    for index, (fact, item) in enumerate(zip(required_facts, facts, strict=True), 1):
        label = f"{response_id} fact judgment {index}"
        if not isinstance(item, dict):
            raise ValueError(f"{label}: expected an object")
        status = item.get("status")
        if not isinstance(status, str) or status not in FACT_STATUSES:
            raise ValueError(f"{label}: expected status correct, missing, or contradicted")
        reason = require_text(item.get("reason"), f"{label} reason")
        fact_reviews.append({"required_fact": fact, "status": status, "reason": reason})
    unsupported = judgment.get("unsupported_claims")
    if not isinstance(unsupported, list):
        raise ValueError(f"{response_id} unsupported_claims: expected a list")
    for index, claim in enumerate(unsupported, 1):
        require_text(claim, f"{response_id} unsupported claim {index}")
    return fact_reviews, unsupported


def score_response(response_id, review, judgment):
    question_id = require_text(review.get("question_id"), f"{response_id} question_id")
    question = require_text(review.get("question"), f"{response_id} question")
    reference = require_text(review.get("reference_answer"), f"{response_id} reference_answer")
    response = review.get("response")
    if not isinstance(response, str):
        raise ValueError(f"{response_id} response: expected a string")
    required_facts = review.get("required_facts")
    if not isinstance(required_facts, list) or not required_facts:
        raise ValueError(f"{response_id} required_facts: expected a nonempty list")
    for index, fact in enumerate(required_facts, 1):
        require_text(fact, f"{response_id} required_facts[{index}]")

    fact_reviews, unsupported = validate_judgment(response_id, required_facts, judgment)
    has_contradiction = any(fact["status"] == "contradicted" for fact in fact_reviews)
    return {
        "response_id": response_id,
        "question_id": question_id,
        "question": question,
        "reference_answer": reference,
        "response": response,
        "facts": fact_reviews,
        "unsupported_claims": unsupported,
        "has_contradiction": has_contradiction,
        "flagged_for_review": bool(unsupported) or has_contradiction,
    }


def collect_reviews(reviews, judgments, key):
    require_same_ids(reviews, judgments, "Judgments")
    require_same_ids(reviews, key, "Model key")
    rubrics = {}
    reviews_by_model = defaultdict(dict)
    for response_id, review in reviews.items():
        model = require_text(key[response_id], f"{response_id} model name")
        record = score_response(response_id, review, judgments[response_id])
        question_id = record["question_id"]
        rubric = (review["question"], review["reference_answer"], review["required_facts"])
        if rubrics.setdefault(question_id, rubric) != rubric:
            raise ValueError(f"Question {question_id!r} has inconsistent text, reference, or required facts")
        if question_id in reviews_by_model[model]:
            raise ValueError(f"Model {model!r} has multiple responses for {question_id!r}")
        reviews_by_model[model][question_id] = record
    for model, items in reviews_by_model.items():
        require_same_ids(rubrics, items, f"Question coverage for model {model!r}")
    return reviews_by_model


def summarize(reviews_by_model):
    models = {}
    for model, questions in sorted(reviews_by_model.items()):
        records = [questions[question_id] for question_id in sorted(questions)]
        counts = Counter(fact["status"] for record in records for fact in record["facts"])
        total = counts.total()
        models[model] = {
            "responses": len(records),
            "facts_correct": counts["correct"],
            "facts_total": total,
            "fact_accuracy": counts["correct"] / total,
            "facts_missing": counts["missing"],
            "facts_contradicted": counts["contradicted"],
            "responses_with_contradictions": sum(record["has_contradiction"] for record in records),
            "responses_with_unsupported_claims": sum(bool(record["unsupported_claims"]) for record in records),
            "responses_flagged": sum(record["flagged_for_review"] for record in records),
            "per_question": records,
        }
    return {
        "questions_per_model": len(next(iter(reviews_by_model.values()))),
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="blinded responses and rubrics in JSONL")
    parser.add_argument("judgments", type=Path, help="rubric judgments in JSONL")
    parser.add_argument("key", type=Path, help="JSON object mapping response IDs to model names")
    parser.add_argument("--output", type=Path, help="summary JSON path, or standard output if omitted")
    args = parser.parse_args()

    try:
        reviews = read_records(args.review)
        judgments = read_records(args.judgments)
        key = json.loads(args.key.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        if not isinstance(key, dict):
            raise ValueError("Model key: expected a JSON object")
        summary = summarize(collect_reviews(reviews, judgments, key))
        output = json.dumps(summary, ensure_ascii=args.output is None, indent=2)
        if args.output is None:
            print(output)
        else:
            if args.output.resolve() in {path.resolve() for path in (args.review, args.judgments, args.key)}:
                raise ValueError("The output path must be different from the input paths")
            args.output.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
