"""Launch the native OCR server with checkpoint input-API compatibility only.

Executed by absolute filename with the upstream repository as cwd. No changes
to weights, prompt, resizing, generation, queueing or HTTP response semantics.
"""
import inspect
from pathlib import Path
import sys
import tempfile


def image_argument(model):
    parameters = inspect.signature(model.infer).parameters
    for name in ('pil_image', 'image_file'):
        if name in parameters:
            return name
    raise RuntimeError('Unsupported OCR infer signature: expected pil_image or image_file')


def infer_image(model, tokenizer, image, base_size, image_size, crop_mode):
    argument = image_argument(model)
    # The pinned image_file implementation creates output_path even when
    # save_results=False. Use a real, private directory and lossless pixels.
    with tempfile.TemporaryDirectory(prefix='eventmem-ocr-') as directory:
        kwargs = dict(prompt='<image>\nFree OCR. ', output_path=directory,
                      base_size=base_size, image_size=image_size,
                      crop_mode=crop_mode, save_results=False,
                      test_compress=True, eval_mode=True)
        if argument == 'pil_image':
            kwargs[argument] = image
        else:
            path = Path(directory) / 'input.png'
            image.save(path, format='PNG')
            kwargs[argument] = str(path)
        result = model.infer(tokenizer, **kwargs)
    if result is None:
        return ''
    if not isinstance(result, str):
        raise TypeError('OCR infer must return text in eval_mode')
    return result


def install(server):
    original_load = server.load_model

    def load(*args, **kwargs):
        result = original_load(*args, **kwargs)
        server.logger.info('OCR input API: %s', image_argument(server.model))
        return result

    def perform(image, base_size, image_size, crop_mode):
        if server.model is None:
            raise RuntimeError('Model is not loaded')
        return infer_image(server.model, server.tokenizer, image,
                           base_size, image_size, crop_mode)

    server.load_model = load
    server.perform_ocr_internal = perform


def main():
    # Match the supervisor's original `-m eventmemagent...` import location.
    sys.path.insert(0, str(Path.cwd()))
    from eventmemagent.services import ocr_server
    install(ocr_server)
    ocr_server.main()


if __name__ == '__main__':
    main()
