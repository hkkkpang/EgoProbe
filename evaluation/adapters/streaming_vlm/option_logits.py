"""MCQ readout over native online KV, without video replay or KV policy changes."""
import math


def candidate_ids(tokenizer, rendered, prompt_ids, count):
    """Require one exact continuation token per letter, including leading space.

    Do not assume encoding 'A' alone equals its encoding after 'Answer:'.
    Reject unsupported tokenizers rather than silently scoring part of a label.
    """
    if count not in (2, 4):
        raise ValueError('Expected two or four MCQ options')
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    if prefix != prompt_ids:
        raise ValueError('Processor/tokenizer QA prompt mismatch')
    result = []
    for i in range(count):
        text = ' ' + chr(65+i)
        ids = tokenizer.encode(rendered+text, add_special_tokens=False)
        if ids[:-1] != prefix or len(ids) != len(prefix)+1:
            raise ValueError('Option label must be one exact continuation token after Answer:')
        if tokenizer.decode([ids[-1]], skip_special_tokens=False) != text:
            raise ValueError('Option label token does not decode to the expected letter')
        result.append(ids[-1])
    if len(set(result)) != count or 151645 in result:
        raise ValueError('Invalid or duplicate option tokens')
    return result


def answer_options(engine, text, count):
    t = engine.torch
    if engine.ids is None or engine.cache is None:
        raise ValueError('Option scoring requires an observed streaming state')
    rendered = engine._append_user([{'type': 'text', 'text': text}]) + 'Answer:'
    inputs = engine.processor(text=[rendered], return_tensors='pt', padding=True).to(engine.device)
    local_ids = inputs['input_ids']
    options = candidate_ids(engine.processor.tokenizer, rendered, local_ids[0].tolist(), count)
    old_length = engine.ids.shape[1]
    cache_length = engine.cache.get_seq_length()
    # Native generate leaves its final token (and sometimes synthetic im_end)
    # uncached. Both are fed on the next forward, never discarded.
    if not 0 <= old_length-cache_length <= 2:
        raise ValueError('Invalid native token/KV boundary before QA')
    if engine.ids[0, -1].item() == engine.token_ids['\n']:
        if local_ids[0, 0].item() != engine.token_ids['\n']:
            raise ValueError('Expected leading newline in serialized QA')
        local_ids = local_ids[:, 1:]
    full_ids = t.cat([engine.ids, local_ids], dim=1)
    n = full_ids.shape[1]
    positions = t.arange(cache_length, n, device=engine.device, dtype=t.long)
    if engine.args.pos_mode == 'shrink':
        engine.args.input_ids = full_ids
    prepared = engine.model.prepare_inputs_for_generation(
        full_ids, past_key_values=engine.cache, attention_mask=t.ones_like(full_ids),
        cache_position=positions, use_cache=True, streaming_args=engine.args)
    # Validate what is actually passed to the native forward, not merely what
    # generate returns. All new QA tokens and any uncached suffix must survive.
    if (not t.is_tensor(prepared.get('input_ids')) or
            not t.equal(prepared['input_ids'], full_ids[:, cache_length:])):
        raise ValueError('Native QA preparation dropped or changed uncached input tokens')
    if (not t.is_tensor(prepared.get('cache_position')) or
            not t.equal(prepared['cache_position'], positions)):
        raise ValueError('Native QA cache_position mismatch')
    if any(prepared.get(key) is not None for key in ('pixel_values', 'pixel_values_videos')):
        raise ValueError('QA scoring must not re-encode video')
    with t.inference_mode():
        output = engine.model(**prepared, return_dict=True)
    logits = output.logits[0, -1].float()
    selected_logits = logits[options]
    if not t.isfinite(selected_logits).all():
        raise ValueError('Non-finite MCQ candidate logits')
    if output.past_key_values.get_seq_length() != n:
        raise ValueError('Native QA forward did not cache the complete prompt')
    winner = int(selected_logits.argmax().item())
    letter = chr(65+winner)
    probabilities = selected_logits.softmax(dim=0)
    details = {
        'answer_mode': 'option_logits', 'answer_prefix': 'Answer:',
        'scores_are': 'raw_next_token_logits', 'probabilities_are': 'conditional_over_options',
        'options': [dict(option_id=f'o{i}', letter=chr(65+i), token_id=token,
                         logit=float(selected_logits[i].item()),
                         conditional_probability=float(probabilities[i].item()))
                    for i, token in enumerate(options)],
        'selected_option_id': f'o{winner}',
        'input_length': n, 'cache_length_before': cache_length,
        'forward_input_tokens': int(prepared['input_ids'].shape[1]),
        'qa_input_tokens': int(local_ids.shape[1]),
        'qa_tokens_verified': True,
    }
    eos = float(logits[151645].item())
    details['eos_logit'] = eos if math.isfinite(eos) else None
    # Lazy continuation, matching native generate's uncached-suffix contract.
    # R2's next forward consumes the selected R1 letter + im_end. The entire
    # dialogue branch is discarded on exit, so independent QAs never see it.
    engine.cache = output.past_key_values
    engine.ids = t.cat([full_ids, t.tensor([[options[winner], 151645]], device=engine.device)], dim=1)
    engine.history.append({'role': 'assistant', 'content': 'Answer: '+letter})
    if engine.config.get('debug_generation', False):
        from .diagnostics import emit
        emit('qa_option_logits', **details)
    return letter, details
