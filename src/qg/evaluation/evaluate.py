"""Corpus BLEU-4, mean ROUGE-L F1, mean METEOR against aligned references."""
import argparse
from qg.common import read_jsonl, write_json


def align(predictions, references):
    p = {r["id"]: r for r in predictions}
    r = {row["id"]: row for row in references}
    if len(p) != len(predictions) or len(r) != len(references):
        raise ValueError("Duplicate IDs")
    if not p or p.keys() != r.keys():
        raise ValueError("Prediction IDs must match the complete reference set exactly")
    ids = sorted(r)
    return [p[i]["prediction"] for i in ids], [r[i]["question"] for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", default="data/processed/test.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from sacrebleu.metrics import BLEU
    from rouge_score.rouge_scorer import RougeScorer
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import wordpunct_tokenize
    preds, refs = align(read_jsonl(args.predictions), read_jsonl(args.references))
    bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=False)
    bleu_score = bleu.corpus_score(preds, [refs]).score
    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    try:
        meteor = sum(meteor_score([wordpunct_tokenize(r)], wordpunct_tokenize(p))
                     for p,r in zip(preds,refs))/len(preds)
    except LookupError as exc:
        raise SystemExit("Run: python -m nltk.downloader wordnet omw-1.4") from exc
    write_json(args.output, dict(count=len(preds), bleu=bleu_score,
        bleu_signature=str(bleu.get_signature()),
        rougeL=sum(rouge.score(r,p)["rougeL"].fmeasure for p,r in zip(preds,refs))/len(preds),
        meteor=meteor, meteor_tokenizer="nltk.wordpunct_tokenize",
        scales={"bleu": "0-100", "rougeL": "0-1", "meteor": "0-1"}))

if __name__ == "__main__":
    main()
