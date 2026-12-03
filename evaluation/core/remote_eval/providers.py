"""Synchronous provider requests with inline images and automatic retries disabled.
"""
import base64
import copy
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from evaluation.adapters.offline_prompts import parse
from .prompts import first_turn_text, question_text


class ProviderHTTPError(RuntimeError):
    def __init__(self, status):
        self.status_code = status
        super().__init__(f'Gemini HTTP {status}; request not automatically retried')


def error_metadata(exc):
    # Do not serialize arbitrary SDK exception messages: they can echo inputs
    # or rejected credentials. Status and type are enough for safe triage.
    status = getattr(exc, 'status_code', None) or getattr(exc, 'code', None)
    return {'type': type(exc).__name__, 'http_status': status if isinstance(status, int) else None}


def build_body(config, root, task, audit, turn_index, previous=None):
    model = config['model']
    turns = task['turns'] if task['turns'] else [{'question': task['question'], 'options': task['options']}]
    if turn_index not in (0, 1) or turn_index >= len(turns):
        raise ValueError('Invalid turn')
    if turn_index == 1 and (not previous or previous['status'] != 'success'
                            or previous['predicted_option_id'] != task['yes_option_id']):
        raise ValueError('R2 requires this task\'s successful Yes result')
    images = []
    for row in audit['images']:
        data = (Path(root)/row['path']).read_bytes()
        images.append(base64.b64encode(data).decode())
    first = first_turn_text(turns[0]['question'], turns[0]['options'])
    params = copy.deepcopy(model['parameters'])
    if model['provider'] == 'openai':
        content = [{'type': 'text', 'text': first}]
        content += [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'+b,
                    'detail': model['image_detail']}} for b in images]
        messages = [{'role': 'user', 'content': content}]
        if turn_index:
            messages += [copy.deepcopy(previous['assistant']), {'role': 'user',
                'content': question_text(turns[1]['question'], turns[1]['options'])}]
        return {'model': model['id'], 'messages': messages, **params}
    parts = [{'text': first}]+[{'inlineData': {'mimeType': 'image/jpeg', 'data': b}} for b in images]
    contents = [{'role': 'user', 'parts': parts}]
    if turn_index:
        # Preserve all model content parts, including opaque thoughtSignature.
        contents += [copy.deepcopy(previous['assistant']), {'role': 'user', 'parts': [
            {'text': question_text(turns[1]['question'], turns[1]['options'])}]}]
    return {'contents': contents, 'generationConfig': {**params, 'mediaResolution': model['media_resolution']}}


def normalize(provider, raw, options):
    if provider == 'openai':
        choices = raw.get('choices', [])
        choice = choices[0] if choices else {}
        message = choice.get('message', {})
        text = message.get('content') or ''
        finish = choice.get('finish_reason')
        assistant = {'role': 'assistant', 'content': text}
        usage = raw.get('usage', {})
        valid_finish = finish == 'stop' and not message.get('refusal')
    else:
        choices = raw.get('candidates', [])
        choice = choices[0] if choices else {}
        assistant = copy.deepcopy(choice.get('content', {'role': 'model', 'parts': []}))
        text = ''.join(p.get('text', '') for p in assistant.get('parts', []) if not p.get('thought'))
        finish = choice.get('finishReason', choice.get('finish_reason'))
        usage = raw.get('usageMetadata', raw.get('usage_metadata', {}))
        valid_finish = finish == 'STOP'
    if not isinstance(text, str):
        text = ''
    predicted = parse(text, options, truncated=not valid_finish)
    return {'raw_output': text, 'predicted_option_id': predicted,
            'status': 'success' if predicted is not None else 'parse_error',
            'error': None, 'assistant': assistant, 'usage': usage,
            'finish_reason': finish, 'raw_response': raw}


class OpenAIProvider:
    def __init__(self, config):
        from openai import OpenAI
        if not os.environ.get('OPENAI_API_KEY'):
            raise ValueError('Set OPENAI_API_KEY on the execution host; never put it in config')
        # Pin the official endpoint, do not inherit an unreviewed proxy base URL.
        self.client = OpenAI(api_key=os.environ['OPENAI_API_KEY'], base_url='https://api.openai.com/v1',
                             max_retries=0, timeout=config['execution']['timeout_sec'])

    def sync(self, body):
        return self.client.chat.completions.create(**body).model_dump(mode='json', exclude_none=True)


class GeminiProvider:
    def __init__(self, config):
        self.key = os.environ.get('GEMINI_API_KEY')
        if not self.key:
            raise ValueError('Set GEMINI_API_KEY on the execution host; never put it in config')
        self.timeout = config['execution']['timeout_sec']
        self.model = config['model']['id']

    def sync(self, body):
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        req = Request(url, data=json.dumps(body).encode(), headers={
            'Content-Type': 'application/json', 'x-goog-api-key': self.key}, method='POST')
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Do not expose headers, request images or credential-bearing URLs.
            raise ProviderHTTPError(exc.code) from None


def connect(config):
    return (OpenAIProvider if config['model']['provider'] == 'openai' else GeminiProvider)(config)
