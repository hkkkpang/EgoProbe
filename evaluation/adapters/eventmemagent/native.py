"""Load pinned upstream code with reader binding and fail-closed decode errors.

The process_video function body otherwise remains upstream's exact AST. This is
not an incremental memory engine; its local state is reset on every invocation.
"""
import ast
import importlib
import re
import sys
from pathlib import Path
from types import MethodType


def bind_ocr_http(source, globals_dict):
    """Keep native OCR requests/results; allow 300s and expose exception types.

    Bind only the pinned OCR method, leaving detection and other clients alone.
    Upstream files stay unchanged; the harness revision records this operational
    recovery when resuming a run. No retries or generation changes are added.
    """
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'ToolManager')
    method = next(x for x in cls.body if isinstance(x, ast.AsyncFunctionDef) and x.name == '_ocr')
    calls = [x for x in ast.walk(method) if isinstance(x, ast.Call)
             and ast.unparse(x.func) == 'aiohttp.ClientTimeout']
    if (len(calls) != 1 or calls[0].args or len(calls[0].keywords) != 1
            or calls[0].keywords[0].arg != 'total'
            or ast.dump(calls[0].keywords[0].value) != ast.dump(ast.Constant(60))):
        raise ValueError('Unexpected native OCR timeout binding')
    original = ast.parse('return f"OCR error: {str(e)}", []').body[0]
    returns = [x for x in ast.walk(method) if isinstance(x, ast.Return)
               and ast.dump(x) == ast.dump(original)]
    if len(returns) != 1:
        raise ValueError('Unexpected native OCR exception binding')
    calls[0].keywords[0].value = ast.Constant(300)
    returns[0].value = ast.parse(
        'return f"OCR error: {type(e).__name__}: {e}; timeout_sec=300; '
        'source={source}; image_size={getattr(image, \'size\', None)}", []'
    ).body[0].value
    namespace = dict(globals_dict)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 '<EventMemAgent OCR HTTP timeout and diagnostics>', 'exec'), namespace)
    return namespace['_ocr']


def install_ocr_client(tool_manager, upstream):
    source = (Path(upstream)/'eventmemagent/agent/tools.py').read_text()
    method = bind_ocr_http(source, tool_manager._ocr.__func__.__globals__)
    tool_manager._ocr = MethodType(method, tool_manager)
    print('EventMemAgent OCR request timeout: 300s; native payload/results; no retries', flush=True)


def shutdown_policy(llm):
    """Explicit lifecycle cleanup for the deployed vLLM 0.11 V1 engine.

    Do not rely on del/GC: the wrapper and its tool callbacks contain cycles.
    Unknown APIs fail visibly; never kill unrelated services or distributed groups.
    """
    core = getattr(getattr(llm, 'llm_engine', None), 'engine_core', None)
    shutdown = getattr(core, 'shutdown', None)
    if not callable(shutdown):
        raise RuntimeError('EventMemAgent policy cleanup requires vLLM V1 engine_core.shutdown')
    print('EventMemAgent: shutting down owned policy worker...', flush=True)
    shutdown()
    print('EventMemAgent: policy worker shutdown returned', flush=True)


def load(upstream):
    root = Path(upstream).resolve()
    if 'eventmemagent' in sys.modules:
        loaded = Path(sys.modules['eventmemagent'].__file__).resolve()
        if root not in loaded.parents: raise ValueError('Conflicting eventmemagent import')
    sys.path.insert(0,str(root))
    agent = importlib.import_module('eventmemagent.agent.video_agent')
    builder = importlib.import_module('eventmemagent.memory.builder')
    process = bind_process((root/'eventmemagent/memory/builder.py').read_text(), vars(builder))
    caption = bind_caption_http((root/'eventmemagent/memory/builder.py').read_text(), vars(builder))
    BoundBuilder = type('PrefixMemoryBuilder',(builder.OnlineMemoryBuilder,), {
        'process_video':process, '_call_vlm_http_api':caption,
        '_record_caption_response':record_caption_response})
    return agent, BoundBuilder


def record_caption_response(self, response, images, max_tokens):
    """Diagnostics only: do not modify requests, responses, retries or decoding."""
    if response.status_code == 200:
        return
    body = response.text
    body = re.sub(r'data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+', '[image omitted]', body)
    key = getattr(self, 'api_key', '')
    if key and key != 'EMPTY':
        body = body.replace(key, '[redacted]')
    body = re.sub(r'Bearer\s+[^\s"\']+', 'Bearer [redacted]', body)
    detail = (f'Caption HTTP {response.status_code}; images={len(images)}; '
              f'sizes={[getattr(im, "size", None) for im in images]}; '
              f'max_tokens={max_tokens}; body={body[:4000]}')
    self._last_caption_http_error = detail
    print(detail, flush=True)


def bind_caption_http(source, globals_dict):
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'OnlineMemoryBuilder')
    method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_call_vlm_http_api')
    loops = [x for x in ast.walk(method) if isinstance(x, ast.For)
             and isinstance(x.target, ast.Name) and x.target.id == 'attempt']
    if len(loops) != 1:
        raise ValueError('Unexpected native caption retry loop')
    loops[0].body[0:0] = ast.parse("if hasattr(self, '_progress'):\n self._progress.emit('caption_http', 'start', attempt=attempt+1)").body
    class Instrument(ast.NodeTransformer):
        count = 0
        def visit_Assign(self, node):
            if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'requests.post':
                self.count += 1
                return [node, *ast.parse('self._record_caption_response(response, images, max_tokens)').body]
            return node
    instrument = Instrument()
    method = instrument.visit(method)
    if instrument.count != 1:
        raise ValueError('Unexpected native caption HTTP request binding')
    namespace = dict(globals_dict)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 '<EventMemAgent caption HTTP diagnostics>', 'exec'), namespace)
    return namespace['_call_vlm_http_api']


def bind_process(source, globals_dict):
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='OnlineMemoryBuilder')
    method = next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='process_video')
    imports = [x for x in method.body if isinstance(x,ast.ImportFrom) and x.module=='decord']
    if len(imports) != 1: raise ValueError('Unexpected native decoder binding')
    i = method.body.index(imports[0])
    method.body[i:i+1] = ast.parse('VideoReader = self._reader_factory\ncpu = lambda index: index').body
    # The native loop silently skips decode failures. Fail closed here: a stop
    # request or invalid input must never become a successful partial memory.
    handlers = [x for x in ast.walk(method) if isinstance(x,ast.ExceptHandler)
                and len(x.body)==1 and isinstance(x.body[0],ast.Continue)]
    if len(handlers) != 1: raise ValueError('Unexpected native decode exception handler')
    handlers[0].body = [ast.Raise()]
    namespace = dict(globals_dict)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                 '<EventMemAgent native builder with prefix reader>', 'exec'), namespace)
    return namespace['process_video']
