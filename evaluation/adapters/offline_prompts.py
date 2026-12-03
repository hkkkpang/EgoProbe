"""MCQ final-answer parsing: never select an answer from unfinished reasoning."""
import re


def question_text(question, options):
    if [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))] or len(options) not in (2, 4):
        raise ValueError('Expected ordered binary or four-option MCQ')
    return question+'\n'+'\n'.join(f'{chr(65+i)}. {o["text"]}' for i,o in enumerate(options))+'\nGive your final answer as a single option letter.'


def parse(raw, options, thinking=False, truncated=False):
    if truncated or not isinstance(raw, str): return None
    if thinking:
        # Opening <think> is often part of the prompt, not generated text.
        if '</think>' not in raw: return None
        raw = raw.rsplit('</think>', 1)[1]
    elif '<think>' in raw:
        if '</think>' not in raw: return None
        raw = raw.rsplit('</think>', 1)[1]
    match = re.fullmatch(r'\s*(?:(?:final answer|answer)\s*:\s*)?(?:\\boxed\{\s*([A-D])\s*\}|\(?([A-D])\)?)[.)]?\s*', raw, re.I)
    if not match: return None
    choice = 'o'+str(ord((match[1] or match[2]).upper())-65)
    return choice if choice in {o['option_id'] for o in options} else None


def messages(question, options, history):
    rows = []
    turns = [(t['question'],t['options'],t['raw_output']) for t in history]+[(question,options,None)]
    for index,(q,opts,answer) in enumerate(turns):
        content = [{'type':'text','text':question_text(q,opts)}]
        if index == 0: content.insert(0, {'type':'video'})
        rows.append({'role':'user','content':content})
        if answer is not None: rows.append({'role':'assistant','content':answer})
    return rows
