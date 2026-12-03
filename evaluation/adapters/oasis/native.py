"""Isolated native imports and official prompt helpers."""
import ast
import importlib
from pathlib import Path
import re
from string import Template
import sys


def query_functions(root):
    """Execute exact official pure helpers, without importing its offline reader.

    No prompt literals or answer extraction algorithm are rewritten here.
    """
    path = Path(root)/'src/scripts/eval.py'
    tree = ast.parse(path.read_text())
    names = {'QUESTION_TEMPLATE_MC','QUESTION_TEMPLATE_OPEN','build_query','extract_answer'}
    selected = []
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            selected.append(node)
        elif isinstance(node,ast.FunctionDef) and node.name in names:
            selected.append(node)
    env = {'Template':Template,'re':re}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),env)
    if not names.issubset(env):
        raise ValueError('Official OASIS query helper contract changed')
    return env['build_query'],env['extract_answer']


def load_modules(root):
    root = Path(root).resolve()
    library = root/'src'
    for name,module in list(sys.modules.items()):
        if name == 'oasis' or name.startswith('oasis.'):
            path = getattr(module,'__file__',None)
            package_paths = list(getattr(module,'__path__',[]) or [])
            # Namespace packages legitimately have no __file__. Every search
            # location must still belong to this pinned checkout, not just one.
            locations = ([path] if path is not None else []) + package_paths
            if not locations or any(not Path(p).resolve().is_relative_to(library) for p in locations):
                raise RuntimeError('OASIS package collision; use a dedicated process')
    if str(library) not in sys.path:
        sys.path.insert(0,str(library))
    model = importlib.import_module('oasis.model')
    types = importlib.import_module('oasis.types')
    config = importlib.import_module('oasis.config')
    return model.OasisModel,types,config.OasisConfig,query_functions(root)
