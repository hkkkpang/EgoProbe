"""Benchmark option formatting around the unchanged official query template."""
import re

VERSION = 'oasis-native-mcq-qa-memory-v1'


def build(question, options, native_build):
    if (not isinstance(question,str) or not question.strip() or len(options) not in (2,4)
            or [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))]
            or any(not isinstance(o['text'],str) or not o['text'].strip() for o in options)):
        raise ValueError('Expected two/four ordered MCQ options and a question')
    return native_build({'type':'multiple_choice','question':question,
                         'options':[f'{chr(65+i)}. {o["text"]}' for i,o in enumerate(options)]})


def parse(raw, options, native_extract):
    if not isinstance(raw,str):
        return None
    # Retain native first <answer> selection; never guess from reasoning text.
    value = native_extract(raw).strip().upper()
    if not re.fullmatch('[A-D]',value):
        return None
    result = f'o{ord(value)-65}'
    return result if result in {o['option_id'] for o in options} else None
