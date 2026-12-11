"""Guard the fixed-action button convention without importing Qt."""
import ast
from pathlib import Path


def test_button_text_is_only_assigned_at_creation():
    # A narrow source-level guard: catches the named button attributes and
    # local button variables used by the current UI. Qt tests cover behaviour.
    root = Path(__file__).resolve().parents[1] / 'src'
    violations = []
    for path in root.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for method in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
            if method.name == '__init__' or (path.name, method.name) == ('PipelineView.py', '_make_disclosure'):
                continue
            for node in ast.walk(method):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != 'setText':
                    continue
                receiver = node.func.value
                name = receiver.attr if isinstance(receiver, ast.Attribute) else receiver.id if isinstance(receiver, ast.Name) else ''
                button_lookup = (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute)
                                 and receiver.func.attr == 'button')
                if 'button' in name or name in {'toggle', 'embedding_start', 'embedding_stop'} or button_lookup:
                    violations.append(f'{path.name}:{node.lineno}')
    assert not violations, violations
