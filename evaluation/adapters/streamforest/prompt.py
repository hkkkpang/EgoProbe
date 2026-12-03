"""Native qwen_2 conversation; benchmark MCQ wording is adapter-specific."""
import re

VERSION = 'streamforest-native-online-mcq-v1'


def formatted(question, options):
    if (not isinstance(question,str) or not question.strip() or len(options) not in (2,4)
            or [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))]
            or any(not isinstance(o['text'],str) or not o['text'].strip() for o in options)):
        raise ValueError('Expected a question with two or four ordered options')
    return question+'\n'+'\n'.join(f'{chr(65+i)}. {o["text"]}' for i,o in enumerate(options))+'\nAnswer with only the option letter.'


def parse(raw, options):
    match = re.fullmatch(r'\s*(?:Answer:\s*)?\(?([A-D])\)?[.)]?\s*', raw or '', re.I)
    option = f'o{ord(match[1].upper())-65}' if match else None
    return option if option in {o['option_id'] for o in options} else None


def render(adapter, question, options, history):
    conv = adapter.native['conversation'].conv_templates['qwen_2'].copy()
    c = adapter.native['constants']
    visual = c.DEFAULT_IMAGE_TOKEN
    if getattr(adapter.model.config,'mm_use_im_start_end',False):
        visual = c.DEFAULT_IM_START_TOKEN+visual+c.DEFAULT_IM_END_TOKEN
    for i, turn in enumerate(history):
        if parse(turn['raw_output'],turn['options']) is None:
            raise ValueError('Cannot continue unparsed dialogue')
        conv.append_message(conv.roles[0], (visual+'\n' if i==0 else '')+formatted(turn['question'],turn['options']))
        conv.append_message(conv.roles[1],turn['raw_output'])
    conv.append_message(conv.roles[0], (visual+'\n' if not history else '')+formatted(question,options))
    conv.append_message(conv.roles[1],None)
    adapter.stop_str = conv.sep if conv.sep_style != adapter.native['conversation'].SeparatorStyle.TWO else conv.sep2
    return conv.get_prompt()
