"""Task-only MCQ wrapper; retain native system/tool instructions."""
import re


def question_text(question, options):
    if len(options) not in (2,4) or [x['option_id'] for x in options] != [f'o{i}' for i in range(len(options))]:
        raise ValueError('Expected ordered binary/four-option MCQ')
    return question + '\n' + '\n'.join(f'{chr(65+i)}. {o["text"]}' for i,o in enumerate(options)) + '\nGive the final option letter in \\boxed{}, following your normal tool-use instructions.'


def parse(raw, options):
    """Accept a letter, optionally followed by its exact option text.

    Only case and whitespace are normalized; no fuzzy or semantic matching.
    Every box must resolve to the same valid option, including explanatory boxes.
    """
    raw = raw or ''
    boxes = re.findall(r'\\boxed\s*\{([^{}]*)\}', raw)
    if len(re.findall(r'\\boxed\b', raw)) != len(boxes): return None
    by_id = {o['option_id']:o for o in options}
    def normalize(text): return ' '.join(text.split()).casefold()
    resolved = []
    for value in boxes or [raw]:
        match = re.fullmatch(r'\s*([A-Da-d])(?:\s*[.):\-]\s*(.+?))?\s*', value, re.DOTALL)
        if not match: return None
        oid = f'o{ord(match[1].upper())-65}'
        if oid not in by_id: return None
        if match[2] is not None:
            text = by_id[oid].get('text')
            if not isinstance(text,str) or not normalize(text): return None
            if normalize(match[2]) != normalize(text): return None
        resolved.append(oid)
    return resolved[0] if len(set(resolved)) == 1 else None
