"""Official chat() prompt construction, accepting already restricted frames."""
from evaluation.adapters.offline_prompts import question_text


def conversation(native, time_message, question, options, history):
    conv = native.conv_templates['qwen_2'].copy()
    turns = [(t['question'],t['options'],t['raw_output']) for t in history]
    turns.append((question,options,None))
    for i,(q,opts,answer) in enumerate(turns):
        prompt = question_text(q,opts)
        if i == 0:
            prompt = f'{native.DEFAULT_IMAGE_TOKEN}\n{time_message.strip()} {prompt}'
        conv.append_message(conv.roles[0],prompt)
        conv.append_message(conv.roles[1],answer)
    stop = conv.sep if conv.sep_style != native.SeparatorStyle.TWO else conv.sep2
    return conv.get_prompt(), stop
