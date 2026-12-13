"""The prompt shared by training and evaluation: change it in one place only."""

INSTRUCTION = (
    "Correct the OCR errors in the text below. Keep the wording, spelling and line breaks "
    "of the original document, and reply with the corrected text only."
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
