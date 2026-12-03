"""Opt-in QA diagnostics to job stdout; never alters generation or consumes RNG."""
import hashlib
import json


def emit(event, **fields):
    print('STREAMING_VLM_DEBUG ' + json.dumps(
        {'event': event, **fields}, ensure_ascii=False), flush=True)


def fingerprint(value):
    """Hash complete tensor contents, not just shapes; bounded CPU transfer blocks.

    Deliberately expensive: debug smoke only, not performance measurement.
    """
    import torch
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            h.update(str((str(x.dtype), str(x.device), tuple(x.shape))).encode())
            flat = x.detach().reshape(-1)
            for start in range(0, flat.numel(), 262144):
                block = flat[start:start+262144].contiguous().view(torch.uint8).cpu()
                h.update(block.numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b'dict')
            for key in sorted(x):
                visit(key)
                visit(x[key])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for item in x:
                visit(item)
        else:
            h.update(json.dumps(x, sort_keys=True, allow_nan=False).encode())
        h.update(b'\x00')
    visit(value)
    return h.hexdigest()


def generation_report(processor, torch, input_ids, sequences):
    n = input_ids.shape[1]
    prefix_matches = sequences.shape[1] >= n and torch.equal(sequences[:, :n], input_ids)
    suffix = sequences[:, n:]
    return {
        'input_length': n, 'output_length': sequences.shape[1],
        'output_prefix_matches_input': bool(prefix_matches),
        'generated_token_ids_at_input_offset': suffix[0].tolist(),
        'output_tail_token_ids': sequences[0, -16:].tolist(),
        'decoded_at_input_offset_with_special_tokens': processor.batch_decode(
            suffix, skip_special_tokens=False)[0],
        'decoded_output_tail_with_special_tokens': processor.batch_decode(
            sequences[:, -16:], skip_special_tokens=False)[0],
        'synthetic_im_end_will_be_appended': sequences[0, -1].item() != 151645,
    }
