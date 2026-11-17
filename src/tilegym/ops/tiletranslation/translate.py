import argparse
import json
import re

from pathlib import Path

def pass_device_context(content):
    return content.replace(
        b"torch.cuda.device(",
        b"torch.get_device_module().device(",
    )

def pass_l2_cache_size(content):
    return content.replace(
        b"torch.cuda.get_device_properties(0).L2_cache_size",
        b"ts.get_l2_cache_size()",
    )

def pass_device_capability(content):
    return content.replace(
        b"torch.cuda.get_device_capability(",
        b"ts.get_device_capability(",
    )

def pass_translator_import(content):
    return b"from tilegym.ops.tiletranslation import translator as ts\n" + content

def pass_launch(content):
    return content.replace(b"ct.launch(", b"ts.launch(")

def pass_current_stream(content):
    return content.replace(
        b"torch.cuda.current_stream(",
        b"torch.accelerator.current_stream(",
    )
def pass_utils_import(content):
    return content.replace(
        b"from .utils import",
        b"from tilegym.ops.cutile.utils import",
    )
def pass_backend(content):
    return content.replace(
        b'backend="cutile"',
        b'backend="tiletranslation"',
    )
def pass_multi_processor_count(content):
    return re.sub(
        rb"torch\.cuda\.get_device_properties\([^()]*\)\.multi_processor_count",
        b"ts.multi_processor_count()",
        content,
    )
def pass_compiler_timeout(content):
    return re.sub(
        rb"ct\.compiler_timeout\([^()]*\)",
        b"ts.dummy()",
        content,
    )
def pass_exhaustive_search(content):
    return content.replace(
        b"ct.tune.exhaustive_search", b"ts.exhaustive_search"
    ).replace(
        b"ct.exhaustive_search", b"ts.exhaustive_search"
    )

def pass_exhaustive_search_import(content):
    # Rewrite the cuda.tile.tune import to the translator's implementation.
    # Must bind the *function* to the name `exhaustive_search` (importing the
    # module as `translator` would leave the bare call at line N undefined).
    # Absolute import: generated files may live in subpackages
    # (tiletranslation/activation/...), where a relative ".translator" would
    # resolve to the wrong package.
    return content.replace(
        b"from cuda.tile.tune import exhaustive_search",
        b"from tilegym.ops.tiletranslation.translator import exhaustive_search",
    ).replace(
        b"from .translator import exhaustive_search",
        b"from tilegym.ops.tiletranslation.translator import exhaustive_search",
    )

def pass_function_rename(content):
    return re.sub(
        rb"(?m)^([ \t]*(?:async[ \t]+)?def[ \t]+\w+)_cutile(?=[ \t]*\()",
        rb"\1_tiletranslation",
        content,
    )


def collect_exports(source: bytes):
    """Return the public API of a cutile op file via AST inspection.

    Scans for functions decorated with ``@register_impl("op_name", ...)`` and
    reports each registered op name together with the function name that
    implements it. The generated tiletranslation backend module keeps the same
    function names (only the backend string changes), so this list is exactly
    what the package ``__init__.py`` needs for its direct-access imports.

    AST-based on purpose: no imports are executed, so files with heavy module
    level state (or transient syntax errors) can still be introspected.
    """
    import ast
    import json

    tree = ast.parse(source)
    exports = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)):
                continue
            if getattr(decorator.func, "id", "") != "register_impl":
                continue
            if not decorator.args:
                continue
            arg = decorator.args[0]
            if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                continue
            exports.append({"op": arg.value, "func": node.name})
            break
    return exports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--rename-cutile-functions", action="store_true")
    parser.add_argument(
        "--exports-json",
        type=Path,
        default=None,
        help="Write the module's register_impl exports (op/func pairs) as JSON to this path.",
    )
    args = parser.parse_args()

    content = args.input_file.read_bytes()

    if args.exports_json is not None:
        exports = collect_exports(content)
        payload = {
            "module": args.input_file.stem,
            "exports": exports,
        }
        args.exports_json.parent.mkdir(parents=True, exist_ok=True)
        args.exports_json.write_text(json.dumps(payload, indent=2) + "\n")
    for transformation in (
        pass_launch,
        pass_current_stream,
        pass_utils_import,
        pass_translator_import,
        pass_backend,
        pass_multi_processor_count,
        pass_compiler_timeout,
        pass_exhaustive_search,
        pass_exhaustive_search_import,
	pass_device_capability,
	pass_l2_cache_size,
	pass_device_context,
    ):
        content = transformation(content)

    if args.rename_cutile_functions:
        content = pass_function_rename(content)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("wb") as output:
        output.write(content)

    print(f"Created: {args.output_file.resolve()}")

if __name__ == "__main__":
    main()
