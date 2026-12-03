"""Parse explicit final answers, never unfinished Qwen reasoning."""
import re
import json
from evaluation.adapters.offline_prompts import parse as parse_letter

PARSER_VERSION = 'qwen35-final-answer-v5'
# Natural-language prefixes are case-insensitive; a bare letter followed by prose
# needs punctuation. Explicit "option b" may instead be followed by whitespace.
LETTER = r'(?:option\s+([A-D])(?=$|[\s.):,;!?/—–\-])|([A-D])(?=\s*(?:$|[.):,;!?/—–\-])))'
PREFIX = (r'(?:(?:the\s+)?(?:correct|final)\s+(?:answer|option)|'
          r'(?:the\s+)?answer|I\s+(?:choose|select))'
          r'\s*(?:is\s*:?|:)?\s*')
DECLARATION = re.compile(r'^(?:(?:therefore|thus|so)[,:]?\s+)?'+PREFIX+LETTER, re.I)
EXPLICIT = re.compile(
    r'\b(?:(?:the\s+)?(?:correct|final)\s+(?:answer|option)|answer)'
    r'\s*(?:is\s*:?|:)\s*'+LETTER, re.I)
ALTERNATIVE = re.compile(
    r'(?:\b(?:or|and|alternatively|maybe|perhaps|possibly)\b|/)'
    r'[^.!?\n]*?\b(?:option\s+[A-D]\b|(?-i:[A-D])\b|[a-d](?=\s*(?:$|[,.;!?)])))', re.I)


def line_choice(line, options):
    choice = parse_letter(line, options)
    if choice is not None:
        return choice
    # Formatting only; full-line match excludes suffix explanations/alternatives.
    plain = line.replace('**', '')
    match = re.fullmatch(
        r'(?:(?:the\s+)?(?:correct|final)\s+(?:answer|option)|answer)'
        r'\s*(?:is\s*:?|:)\s*([A-D])[.]?', plain, re.I)
    if match:
        choice = 'o'+str(ord(match[1].upper())-65)
        return choice if choice in {o['option_id'] for o in options} else None
    match = re.fullmatch(r'([A-D])[.):]\s+(.+)', plain, re.I)
    if match:
        choice = 'o'+str(ord(match[1].upper())-65)
        selected = [o for o in options if o['option_id'] == choice]
        if len(selected) == 1:
            expected = ' '.join(selected[0]['text'].split()).casefold()
            actual = ' '.join(match[2].split()).casefold()
            if actual in (expected, expected+'.'):
                return choice
    return None


def parse_answer(raw, options, thinking=False, truncated=False):
    if truncated or not isinstance(raw, str):
        return None
    if thinking or '<think>' in raw:
        if '</think>' not in raw:
            return None
        raw = raw.rsplit('</think>', 1)[1]
    if '<think>' in raw or '</think>' in raw:
        return None
    raw = re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$', '', raw).strip()
    # Formatting wrappers, not content inference.
    raw = re.sub(r'^```(?:json|text)?\s*\n([\s\S]*?)\n```$', r'\1', raw, flags=re.I)
    raw = raw.replace('**', '').replace('`', '')
    raw = re.sub(r'(?m)^\s*#{1,6}\s+', '', raw)
    def exact_text(value):
        norm = lambda s: ' '.join(s.strip().rstrip('.!').split()).casefold()
        hits = [o['option_id'] for o in options if norm(o['text']) == norm(value)]
        return hits[0] if len(hits) == 1 else None
    # Only an explicit single-field answer object; never arbitrary JSON metadata.
    if raw.startswith('{'):
        try:
            obj = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(obj, dict) or len(obj) != 1 or next(iter(obj)) not in ('answer','final_answer','option'):
            return None
        value = next(iter(obj.values()))
        if not isinstance(value,str): return None
        return line_choice(value,options) or exact_text(value)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return None
    choice = line_choice(lines[-1], options) or exact_text(lines[-1])
    declarations = []
    for line in lines:
        # Anchored affirmative declarations can be followed by an explanation.
        match = DECLARATION.match(line)
        if match:
            tail = line[match.end():].strip()
            if ALTERNATIVE.search(tail):
                return None
            picked = 'o'+str(ord((match[1] or match[2]).upper())-65)
            if picked not in {o['option_id'] for o in options}: return None
            # Reject an explicitly attached text that names another option.
            attached = tail.lstrip('.):,;—–- ').strip()
            text_choice = exact_text(attached)
            if text_choice is not None and text_choice != picked: return None
            declarations.append(picked)
        boxed = re.fullmatch(r'\$?\\boxed\{\s*([A-D])\s*\}\$?[.]?', line, re.I)
        if boxed:
            declarations.append('o'+str(ord(boxed[1].upper())-65))
    if choice is None and declarations:
        choice = declarations[-1]
    if not declarations and len({line_choice(line,options) for line in lines
                                  if line_choice(line,options) is not None}) > 1:
        return None  # A reproduced option list is not a final answer.
    if choice is None:
        return None
    # Do not mistake option lists in explanations for final declarations.
    # Reject conflicting explicit answer statements or standalone answer letters.
    if choice not in {o['option_id'] for o in options}: return None
    declared = set(declarations) | {'o'+str(ord((m[1] or m[2]).upper())-65)
                                   for m in EXPLICIT.finditer(raw)}
    for line in lines[:-1]:
        earlier = parse_letter(line, options)
        if earlier is not None:
            declared.add(earlier)
    if declared - {choice}:
        return None
    return choice
