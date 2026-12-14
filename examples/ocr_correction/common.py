"""The prompt and text layout shared by training and evaluation: change them in one place only."""
import re
import unicodedata

LAYOUTS = ("paragraphs", "lines")

INSTRUCTION = (
    "You are an expert in recovering OCR text. Recover the text below, from a 19th-century "
    "British periodical: correct the OCR errors, keep the wording and spelling of the "
    "original, and reply with the recovered text only."
)


def prompt_messages(ocr_text: str) -> list[dict]:
    """The chat messages that ask the model to correct `ocr_text`."""
    return [{"role": "user", "content": f"{INSTRUCTION}\n\n{ocr_text}"}]


def to_prompt_completion(example: dict) -> dict:
    """Turn a dataset row into TRL's conversational prompt-completion format."""
    return {
        "prompt": prompt_messages(example["ocr"]),
        "completion": [{"role": "assistant", "content": example["text"]}],
    }


def unwrap(text: str) -> str:
    """
    Join a text's lines into one paragraph: a word hyphenated across a line break is
    rejoined, and every other line break becomes a space.
    """
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1\2", text)
    return " ".join(text.split())


def normalise(text: str) -> str:
    """
    The text as scored by the normalised error rates: lower case, one form of each quote
    and dash, a run of one repeated mark ("....", "----") as one mark, no space before
    punctuation, and whitespace collapsed. Typing conventions like these are not OCR errors,
    and most readers and uses of the text are indifferent to them.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[‘’‚‛`´]", "'", text)
    text = re.sub(r"[“”„‟«»]", '"', text)
    text = re.sub(r"[‐‑‒–—―]", "-", text)
    # A run of one mark, spaced or not, becomes the mark, followed by a space if it had one
    text = re.sub(
        r"([^\w\s])(?:\s*\1)+", lambda m: m[1] + (" " if re.search(r"\s", m[0]) else ""), text
    )
    text = re.sub(r"\s+([,.;:!?)\]])", r"\1", text)
    return " ".join(text.split()).lower()
