"""Native observed-frame time text; no source metadata or future question."""
import math
import re

OBSERVATION = 'Describe what is happening in the video, including visible objects, actions, and changes.'
VERSION = 'streaming-vlm-native-video-time-commentary-mcq-v4'


def time_label(timestamps):
    if not timestamps or any(not math.isfinite(t) or t < 0 for t in timestamps):
        raise ValueError('Expected finite observed timestamps')
    if list(timestamps) != sorted(set(timestamps)):
        raise ValueError('Timestamps must be strictly increasing')
    # Round down: formatting must not advertise a time after the observed frame.
    start, end = (math.floor(t*10)/10 for t in (timestamps[0], timestamps[-1]))
    return f'Time={start:.1f}-{end:.1f}s'


def mcq(question, options):
    if len(options) not in (2, 4) or [o['option_id'] for o in options] != [f'o{i}' for i in range(len(options))]:
        raise ValueError('Expected two or four ordered options')
    choices = '\n'.join(f'{chr(65+i)}. {o["text"]}' for i, o in enumerate(options))
    return f'{question}\n\n{choices}\n\nAnswer with only the letter of the correct option.'


def parse_option(text, options):
    match = re.fullmatch(r'\s*([A-D])[.!]?\s*', text or '')
    option = f'o{ord(match[1])-65}' if match else None
    return option if option in {o['option_id'] for o in options} else None
