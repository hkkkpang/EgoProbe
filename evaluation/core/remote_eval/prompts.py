"""API-only task wording, shared by API providers."""

VERSION = 'api-egocentric-mcq-no-clock-v2'
VIDEO_CONTEXT = (
    'The provided images are sampled frames from an egocentric video,\n'
    'arranged in chronological order.'
)
ANSWER_INSTRUCTION = (
    'Select the best answer.\n'
    'Respond with only the option letter, without explanation.'
)


def question_text(question, options):
    if (not isinstance(question, str) or not question.strip()
            or len(options) not in (2, 4)
            or [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))]
            or any(not isinstance(o['text'], str) or not o['text'].strip() for o in options)):
        raise ValueError('Expected a question and two/four ordered text options')
    choices = '\n'.join(f'{chr(65+i)}. {o["text"]}' for i, o in enumerate(options))
    return f'{question}\n\n{choices}\n\n{ANSWER_INSTRUCTION}'


def first_turn_text(question, options):
    return VIDEO_CONTEXT+'\n\n'+question_text(question, options)
