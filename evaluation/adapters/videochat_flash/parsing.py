"""VideoChat-Flash-only parser. Conservative formatting, no semantic guessing.

Initially based on the existing LLaVA parser; kept independent so changes cannot
alter another model\u0027s scoring or resume behavior.
"""
import json
import re

PARSER_VERSION = 'videochat-flash-final-answer-v1'
PREFIX = re.compile(
    r'^(?:(?:therefore|thus|so)[,:]?\s+)?'
    r'(?:(?:the\s+)?(?:(?:correct|final)\s+)?(?:answer|option|choice)'
    r'\s*(?:is\s*:?|:)\s*|I\s+(?:choose|select)\s+)', re.I)
INVALID = object()


def normalize(text):
    return ' '.join(text.strip().rstrip('.!').split()).casefold()


def parse_answer(raw, options, *, truncated=False):
    if truncated or not isinstance(raw, str):
        return None
    if [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))] or len(options) not in (2, 4):
        return None
    # Never interpret unfinished reasoning as a final answer.
    if '<think>' in raw or '</think>' in raw:
        if '</think>' not in raw:
            return None
        raw = raw.rsplit('</think>', 1)[1]
    if '<think>' in raw or '</think>' in raw:
        return None
    raw = re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$', '', raw).strip()
    raw = re.sub(r'^```(?:json|text)?\s*\n([\s\S]*?)\n```$', r'\1', raw, flags=re.I)
    if raw.startswith('{'):
        try:
            pairs = json.loads(raw, object_pairs_hook=lambda rows: rows)
        except ValueError:
            return None
        if not isinstance(pairs, list) or len(pairs) != 1:
            return None
        key, value = pairs[0]
        if key not in ('answer', 'final_answer', 'option', 'choice') or not isinstance(value, str):
            return None
        # A JSON answer must itself be a single answer, not another document.
        if '\n' in value or value.lstrip().startswith('{'):
            return None
        raw = value
    raw = raw.replace('**', '').replace('`', '')
    raw = re.sub(r'(?m)^\s*#{1,6}\s+', '', raw)
    texts = [normalize(o['text']) for o in options]

    def exact(value):
        hits = [i for i, text in enumerate(texts) if text == normalize(value)]
        return hits[0] if len(hits) == 1 else None

    def atom(value):
        # Exact option text is checked together with letter interpretation so
        # option texts that are themselves letters cannot silently conflict.
        text_choice = exact(value)
        match = re.fullmatch(r'(?:option\s+)?(?:\(([A-D])\)|([A-D])\)?)[.!]?', value, re.I)
        box = re.fullmatch(r'\$?\\boxed\{\s*([A-D])\s*\}\$?[.!]?', value, re.I)
        label = match or box
        if label:
            index = ord((label[1] or label[2]).upper())-65
            if index >= len(options) or (text_choice is not None and index != text_choice):
                return INVALID
            return index
        if text_choice is not None:
            return text_choice
        labelled = re.fullmatch(r'(?:option\s+)?\(?([A-D])\)?\s*[.):,\-—–]\s*(.+)', value, re.I)
        if labelled:
            index = ord(labelled[1].upper())-65
            # Attached answer text must match the letter, not another option.
            return index if index < len(options) and exact(labelled[2]) == index else INVALID
        return None

    def answer_value(value):
        result = atom(value)
        if result is not None and result is not INVALID:
            return result
        # Accept a clearly separated rationale, not arbitrary trailing text.
        parts = re.split(r'\s*[,.;]?\s+because\s+', value, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            # Do not discard a correction/alternative hidden in the rationale.
            # Conservative: ambiguous explanations remain parse errors.
            if not parts[1].strip() or re.search(
                r'\b(?:or|alternatively|maybe|perhaps|possibly|actually|instead)\b|'
                r'\b(?:answer|option|choice)\s*(?:is\b|:)|'
                r'\bI\s+(?:choose|select)\b', parts[1], re.I):
                return INVALID
            return atom(parts[0])
        return result

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    declarations, plain = [], []
    for line in lines:
        prefix = PREFIX.match(line)
        value = line[prefix.end():] if prefix else line
        result = answer_value(value)
        if result is INVALID or (prefix and result is None):
            return None
        if result is not None:
            (declarations if prefix else plain).append(result)
        elif re.search(r'\b(?:perhaps|maybe|possibly|alternatively|actually|instead)\b', line, re.I):
            return None
        elif declarations or plain:
            # A trailing unparsed line may retract the answer. Never silently
            # discard it. A rationale may precede a final answer, or be joined
            # with the explicitly supported "because" separator.
            return None
    if declarations:
        # Other answer lines must agree; deliberately reject reproduced option
        # lists rather than accidentally treating the last item as an answer.
        choices = set(declarations + plain)
    else:
        if not lines or answer_value(lines[-1]) is None:
            return None
        choices = set(plain)
    if len(choices) != 1:
        return None
    return options[choices.pop()]['option_id']
