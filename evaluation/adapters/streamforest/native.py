"""Call upstream functions; never patch the model or reimplement memory merging."""
import importlib
from pathlib import Path
import sys


def load_modules(root):
    root = Path(root).resolve()
    if not (root/'llava/model/language_model/llava_qwen.py').is_file():
        raise ValueError('Missing StreamForest checkout')
    for name, module in list(sys.modules.items()):
        if name == 'llava' or name.startswith('llava.'):
            file = getattr(module, '__file__', None)
            if not file or not Path(file).resolve().is_relative_to(root):
                raise RuntimeError('Conflicting llava package; use a dedicated StreamForest process')
    sys.path.insert(0, str(root))
    return dict(
        builder=importlib.import_module('llava.model.builder'),
        language=importlib.import_module('llava.model.language_model.llava_qwen'),
        memory=importlib.import_module('llava.model.multimodal_projector.memory_manager'),
        conversation=importlib.import_module('llava.conversation'),
        utils=importlib.import_module('llava.mm_utils'),
        constants=importlib.import_module('llava.constants'))


def generate(adapter, text):
    t, model = adapter.torch, adapter.model
    ids = adapter.native['utils'].tokenizer_image_token(
        text, adapter.tokenizer, adapter.native['constants'].IMAGE_TOKEN_INDEX,
        return_tensors='pt').unsqueeze(0).to(adapter.device)
    if int((ids == adapter.native['constants'].IMAGE_TOKEN_INDEX).sum()) != 1:
        raise ValueError('Expected exactly one visual placeholder per dialogue')
    features = model.get_model().mm_projector.mlp(adapter.memory_tokens)
    # Flat branch uses images only as layout metadata; pass the real latest frame,
    # never fabricated pixels or a replayed prefix. It does not encode these pixels.
    expected = ids.shape[1]-1+features.shape[1]
    limit = getattr(model.config, 'tokenizer_model_max_length', None)
    if limit is not None and expected > limit:
        raise ValueError('Native input assembly would truncate the question or visual memory')
    max_context = getattr(model.config, 'max_position_embeddings', adapter.context_len)
    if expected + adapter.config['max_new_tokens'] > max_context:
        raise ValueError('Dialogue exceeds native context length')
    prepared = model.prepare_inputs_labels_for_LLM(
        ids, None, ids.ne(adapter.tokenizer.pad_token_id).long(), None, None,
        [adapter.latest_pixels], [features], ['video'], image_sizes=[adapter.image_size])
    _, positions, mask, _, embeds, _ = prepared
    if embeds is None or embeds.shape[1] != expected:
        raise ValueError('Unexpected native multimodal assembly length')
    stop = adapter.native['utils'].KeywordsStoppingCriteria([adapter.stop_str], adapter.tokenizer, ids)
    # Exactly the super().generate used inside upstream generate_online; invoking
    # model.generate would re-enter its image encoding wrapper.
    output = super(adapter.native['language'].LlavaQwenForCausalLM, model).generate(
        position_ids=positions, attention_mask=mask, inputs_embeds=embeds,
        do_sample=False, num_beams=1, max_new_tokens=adapter.config['max_new_tokens'],
        use_cache=True, stopping_criteria=[stop], pad_token_id=adapter.tokenizer.pad_token_id)
    raw = adapter.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
    if adapter.stop_str and raw.endswith(adapter.stop_str):
        raw = raw[:-len(adapter.stop_str)].strip()
    return raw
