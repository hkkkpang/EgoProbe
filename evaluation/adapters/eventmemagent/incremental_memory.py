"""Persistent form of the pinned native builder's frame loop.

Query boundaries never finalize events. Unlike process_video(), there is no
special last-frame suppression. Caption/image helpers remain upstream methods.
"""
import base64
import copy
import random
from io import BytesIO

import numpy as np
from PIL import Image


class IncrementalMemory:
    def __init__(self, builder, seed):
        self.builder = builder
        self.seed = seed
        self.rng = random.Random(seed)
        self.current = self.empty_event()
        self.short = []
        self.long = []
        self.next_index = 0
        self.frames_seen = 0
        self.last_source_sec = None

    @staticmethod
    def empty_event():
        return {'frames': [], 'accumulated_sum': None, 'total_frames_seen': 0}

    def count(self):
        return len(self.current['frames']) + sum(len(e['frames']) for e in self.short)

    def evict(self):
        old = self.short[0]
        event = self.builder._create_event(old['frames'], len(self.long))
        if not event:
            raise RuntimeError('Native event construction returned no event')
        change = None
        if self.long:
            previous = self.long[-1]
            try:
                image = Image.open(BytesIO(base64.b64decode(previous['first_frame_base64'])))
            except Exception:
                image = None  # Same native handling of unavailable anchor.
            if image is not None:
                change = self.builder._generate_change_description(
                    image, old['frames'][0]['image'],
                    (previous['start_time'], previous['end_time']),
                    (event['start_time'], event['end_time']))
        # Commit the event only after all remote work succeeds.
        if change is not None:
            self.long[-1]['change_to_next'] = change
            event['change_from_previous'] = change
        self.short.pop(0)
        self.long.append(event)

    def step(self, array, frame_index, fps, source_sec):
        b = self.builder
        image = Image.fromarray(array)
        floating = array.astype(np.float64)
        frame = {'image': image, 'timestamp': frame_index / fps,
                 'frame_idx': frame_index, 'array_float': floating}
        n = len(self.current['frames'])
        boundary = False
        if n >= b.short_term_min_frames:
            avg = Image.fromarray((self.current['accumulated_sum'] / n).astype(np.uint8))
            boundary = b._is_event_boundary(avg, image)
        if boundary:
            self.short.append(self.current)
            self.current = {'frames': [frame], 'accumulated_sum': floating.copy(),
                            'total_frames_seen': 1}
            while self.count() > b.short_term_max_frames and self.short:
                self.evict()
        else:
            while self.count() >= b.short_term_max_frames and self.short:
                self.evict()
            current = self.current
            n = len(current['frames'])
            current['total_frames_seen'] += 1
            if n >= b.short_term_max_frames:
                if self.rng.random() < b.short_term_max_frames / current['total_frames_seen']:
                    removed = current['frames'].pop(self.rng.randint(0, n - 1))
                    current['accumulated_sum'] -= removed['array_float']
                    current['accumulated_sum'] += floating
                    current['frames'].append(frame)
            else:
                current['frames'].append(frame)
                if current['accumulated_sum'] is None:
                    current['accumulated_sum'] = floating.copy()
                else:
                    current['accumulated_sum'] += floating
        self.frames_seen += 1
        self.last_source_sec = source_sec

    def snapshot(self):
        # Formatting a query snapshot must never mutate live event buffers.
        frames = [f for e in self.short for f in e['frames']] + self.current['frames']
        frames = frames[-self.builder.short_term_max_frames:]
        scale = self.builder._compute_uniform_scale_ratio(frames)
        stm = []
        for i, frame in enumerate(frames):
            image = self.builder._resize_and_pad_image(frame['image'], scale)
            labeled = self.builder._add_frame_label(image, i, frame['timestamp'])
            buf = BytesIO(); labeled.save(buf, format='JPEG', quality=85)
            stm.append({'image': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode(),
                        'frame_index': i, 'timestamp': frame['timestamp']})
        return copy.deepcopy(self.long), stm

    def state(self):
        return {'current': self.current, 'short': self.short, 'long': self.long,
                'next_index': self.next_index, 'frames_seen': self.frames_seen,
                'last_source_sec': self.last_source_sec, 'rng': self.rng.getstate()}

    def restore(self, state):
        for key in ('current', 'short', 'long', 'next_index', 'frames_seen', 'last_source_sec'):
            setattr(self, key, state[key])
        self.rng.setstate(state['rng'])
        if self.count() > self.builder.short_term_max_frames:
            raise ValueError('Invalid checkpoint STM budget')
