"""Conservative native-chat MCQ parsing; never infer an answer from prose."""
import re
from evaluation.adapters.offline_prompts import parse as parse_letter

PARSER_VERSION = 'internvl-letter-option-text-v2'


def normalize(text):
    return ' '.join(text.split()).casefold()


def parse_answer(raw, options, truncated=False):
    if truncated or not isinstance(raw, str):
        return None
    choice = parse_letter(raw, options, truncated=truncated)
    if choice is not None:
        return choice
    # Match the entire response, not the first letter occurring in a sentence.
    match = re.fullmatch(
        r'\s*(?:(?:final answer|answer)\s*:\s*)?'
        r'(?:\(([A-D])\)|([A-D])[.):])\s+(.+?)\s*', raw, re.I | re.S)
    if not match:
        return None
    choice = 'o' + str(ord((match[1] or match[2]).upper()) - ord('A'))
    selected = [o for o in options if o['option_id'] == choice]
    if len(selected) != 1:
        return None
    text = normalize(match[3])
    expected = normalize(selected[0]['text'])
    # Permit one sentence-final period, but no explanations or paraphrases.
    if text not in (expected, expected + '.'):
        return None
    return choice
