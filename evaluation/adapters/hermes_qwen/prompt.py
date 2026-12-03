"""Official MCQ wording, with explicit transcript re-prefill for round two."""
import re
import unicodedata

VERSION = 'hermes-native-mcq-transcript-v2'


def formatted(question, options):
    n = len(options)
    if (not isinstance(question, str) or not question.strip() or n not in (2,4)
            or [o['option_id'] for o in options] != [f'o{i}' for i in range(n)]
            or any(not isinstance(o['text'], str) or not o['text'].strip() for o in options)):
        raise ValueError('Expected question and two/four ordered text options')
    choices = '\n'.join(f'({chr(65+i)}) {o["text"]}' for i,o in enumerate(options))
    return f'Question: {question}\nOptions:\n{choices}\nOnly give the best option.'


def _normalized_option_text(text):
    """Normalize presentation-only differences without changing answer meaning."""
    text = unicodedata.normalize('NFKC', text)
    text = ' '.join(text.split()).casefold()
    return re.sub(r'[.!?]+$', '', text).rstrip()


def parse_option(text, options):
    if not isinstance(text, str):
        return None
    option_by_id = {o['option_id']: o['text'] for o in options}

    # Retain support for constrained generations such as ``B`` and ``(B)``.
    bare = re.fullmatch(r'\s*\(?([A-D])\)?[.!]?\s*', text)
    if bare:
        result = f'o{ord(bare[1])-65}'
        return result if result in option_by_id else None

    # Native HERMES primes generation with ``Best option: (`` and commonly
    # returns ``B) option text``.  Accept that form only when the trailing text
    # agrees with the option selected by the label.  This deliberately rejects
    # label/text contradictions and free-form explanations.
    labeled = re.fullmatch(r'\s*\(?([A-D])\)\s+(.+?)\s*', text)
    if not labeled:
        return None
    result = f'o{ord(labeled[1])-65}'
    expected = option_by_id.get(result)
    if expected is None:
        return None
    return result if _normalized_option_text(labeled[2]) == _normalized_option_text(expected) else None


def input_text(model, question, options, history):
    current = formatted(question, options)
    # The native priming cache already ends in an open user turn.
    prefix = ''
    for turn in history:
        if parse_option(turn['raw_output'], turn['options']) is None:
            raise ValueError('Cannot build history from an unparsed answer')
        previous = formatted(turn['question'], turn['options'])
        # Include the assistant prefix that actually conditioned generation,
        # followed by the actual raw generation, never a ground-truth answer.
        prefix += (model.get_prompt(previous, mc=True) + turn['raw_output']
                   + '<|im_end|>\n<|im_start|>user\n')
    return {'question': question, 'formatted_question': current,
            'prompt': prefix + model.get_prompt(current, mc=True)}
