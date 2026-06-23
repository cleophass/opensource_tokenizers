from pathlib import Path
from tokenizers import Tokenizer


def tokenize(phrase: str, json_path: str | Path) -> dict:
    tok = Tokenizer.from_file(str(json_path))
    encoded = tok.encode(phrase)
    return {
        "model":  Path(json_path).parent.name,
        "vocab":  tok.get_vocab_size(),
        "tokens": encoded.tokens,
        "ids":    encoded.ids,
        "count":  len(encoded.ids),
    }


TOKENIZER_PATHS = {
    "mistral":  "artifacts/mistral/tokenizer.json",
    "qwen":     "artifacts/qwen/tokenizer.json",
    "gemma":    "artifacts/gemma/tokenizer.json",
    "deepseek": "artifacts/deepseek/tokenizer.json",
}


def test_all(phrase: str) -> None:
    print(f"\nPhrase : {phrase!r}\n")
    for name, path in TOKENIZER_PATHS.items():
        result = tokenize(phrase, path)
        print(f"  [{name:8}]  {result['count']:2} tokens  {result['tokens']}")


if __name__ == "__main__":
    test_all("Le modèle Mistral est puissant.")
    test_all("def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)")
    test_all("🚀🔥")
