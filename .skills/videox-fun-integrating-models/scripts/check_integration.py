#!/usr/bin/env python3
"""Read-only checks for scoped VideoX-Fun integration changes.

Run from the target Git checkout; the skill may itself be installed elsewhere.
"""
import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path


def git(root, *args, check=True):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    if check and result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result


def paths_from(result):
    return {os.fsdecode(path) for path in result.stdout.split(b"\0") if path}


def public_utils(root):
    path = root / "videox_fun" / "utils" / "__init__.py"
    if not path.is_file():
        return set()
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as exc:
        raise RuntimeError(f"Cannot inspect utility exports: {exc}") from exc
    return {
        item.asname or item.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for item in node.names
        if item.name != "*"
    }


def check_source(label, data, suffix, exports):
    failures = 0
    if suffix == ".py":
        try:
            compile(data, label, "exec")
            tree = ast.parse(data, filename=label)
        except (SyntaxError, ValueError) as exc:
            print(f"ERROR {label}: {exc}")
            return 1
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("videox_fun.utils."):
                names = [item.name for item in node.names if item.name in exports]
                if names:
                    print(f"NOTE {label}:{node.lineno}: {', '.join(names)} also exported by videox_fun.utils")
    elif suffix == ".sh":
        result = subprocess.run(["bash", "-n"], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode:
            print(f"ERROR {label}: {result.stderr.decode(errors='replace').strip()}")
            failures += 1
    return failures


class FunctionInventory(ast.NodeVisitor):
    def __init__(self):
        self.stack = []
        self.names = []

    def visit_FunctionDef(self, node):
        qualified = ".".join([*self.stack, node.name])
        if not self.stack or self.stack[0] == "main":
            self.names.append(qualified)
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        pass


def function_inventory(tree):
    visitor = FunctionInventory()
    visitor.visit(tree)
    return list(dict.fromkeys(visitor.names))


def cleanup_counts(tree):
    fn = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == "log_validation"), None)
    if fn is None:
        return None
    calls = [
        ast.unparse(n.func)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
    ]
    return {
        name: calls.count(name)
        for name in ("gc.collect", "torch.cuda.empty_cache", "torch.cuda.ipc_collect")
    }


def compare_scripts(root, target, reference):
    try:
        target_tree = ast.parse((root / target).read_bytes(), filename=target)
        reference_tree = ast.parse((root / reference).read_bytes(), filename=reference)
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"ERROR comparing scripts: {exc}")
        return 1
    target_names = function_inventory(target_tree)
    reference_names = function_inventory(reference_tree)
    common = set(target_names) & set(reference_names)
    target_order = [name for name in target_names if name in common]
    reference_order = [name for name in reference_names if name in common]
    print(f"Script comparison: {target} vs {reference}; {len(common)} common function names")
    if target_order != reference_order:
        print("NOTE common function order differs; inspect whether the algorithm requires it")
        print("  target:", ", ".join(target_order))
        print("  reference:", ", ".join(reference_order))
    for name in ("log_validation", "main.save_model_hook", "main.load_model_hook"):
        if name in reference_names and name not in target_names:
            print(f"NOTE {name} exists only in the reference; inspect its replacement")
    target_cleanup = cleanup_counts(target_tree)
    reference_cleanup = cleanup_counts(reference_tree)
    if target_cleanup is not None and reference_cleanup is not None:
        for name, count in reference_cleanup.items():
            if target_cleanup[name] < count:
                print(f"NOTE validation {name}: target={target_cleanup[name]}, reference={count}; inspect cleanup paths")
    return 0


def heading_number(title):
    number = re.match(r"(\d+(?:\.\d+)*)(?=[.\s])", title)
    if number:
        return number.group(1)
    number = re.match(r"([一二三四五六七八九十]+)[、.．\s]", title)
    if not number:
        return None
    digits = dict(zip("一二三四五六七八九", range(1, 10)))
    token = number.group(1)
    if "十" in token:
        before, after = token.split("十", 1)
        return str(digits.get(before, 1) * 10 + digits.get(after, 0))
    return str(digits[token]) if token in digits else None


def strip_shell_comment(line):
    quote = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()
    return line


def markdown_signature(path):
    headings, blocks, current = [], [], []
    marker = None
    shell = False
    fence_pattern = r"^\s*(`{3,}|~{3,})(.*)$"
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(fence_pattern, line)
        if match:
            token, info = match.groups()
            if marker is None:
                marker = token
                shell = info.strip().lower() in ("bash", "sh", "shell")
                current = []
            elif token[0] == marker[0] and len(token) >= len(marker) and not info.strip():
                if shell:
                    blocks.append(tuple(current))
                marker, shell = None, False
            continue
        if marker is not None:
            stripped = line.strip()
            if shell and stripped and not stripped.startswith("#"):
                current.append(strip_shell_comment(stripped))
            continue
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            headings.append((len(match.group(1)), heading_number(match.group(2))))
    return headings, blocks


def compare_docs(root, english, chinese):
    try:
        left, left_blocks = markdown_signature(root / english)
        right, right_blocks = markdown_signature(root / chinese)
    except (OSError, UnicodeError) as exc:
        print(f"ERROR comparing docs: {exc}")
        return 1
    print(f"Document comparison: {english} vs {chinese}")
    if left != right:
        print(f"NOTE heading structure differs: English={len(left)}, Chinese={len(right)}")
    if len(left_blocks) != len(right_blocks):
        print(f"NOTE shell block count differs: English={len(left_blocks)}, Chinese={len(right_blocks)}")
    for index, (en, zh) in enumerate(zip(left_blocks, right_blocks), 1):
        if en != zh:
            print(f"NOTE shell block {index} differs; compare commands and intentional translations")
    return 0



def changed_readme_pairs(root, changed):
    pairs = set()
    for name in changed:
        path = Path(name)
        if not path.name.startswith("README_TRAIN") or path.suffix != ".md":
            continue
        stem = path.stem.removesuffix("_zh-CN")
        english = path.with_name(stem + ".md")
        chinese = path.with_name(stem + "_zh-CN.md")
        if (root / english).is_file() and (root / chinese).is_file():
            pairs.add((str(english), str(chinese)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Git baseline including any staged/worktree changes (default: HEAD)")
    parser.add_argument("--compare-scripts", nargs=2, action="append", default=[],
                        metavar=("TARGET", "REFERENCE"), help="Report structural differences; may be repeated")
    parser.add_argument("--compare-docs", nargs=2, action="append", default=[],
                        metavar=("EN", "ZH"), help="Report bilingual structure/command differences; may be repeated")
    parser.add_argument("paths", nargs="+", metavar="PATH", help="Limit checks to these repository paths")
    args = parser.parse_args()

    root_result = git(Path.cwd(), "rev-parse", "--show-toplevel", check=False)
    if root_result.returncode:
        print("ERROR: run from the target Git checkout", file=sys.stderr)
        return 2
    root = Path(os.fsdecode(root_result.stdout.strip()))
    try:
        base = git(root, "rev-parse", "--verify", f"{args.base}^{{commit}}").stdout.decode().strip()
        diff_args = ("--name-only", "--diff-filter=ACDMRTUXB", "-z")
        staged = paths_from(git(root, "diff", "--cached", *diff_args, base, "--", *args.paths))
        working = paths_from(git(root, "diff", *diff_args, base, "--", *args.paths))
        unstaged = paths_from(git(root, "diff", *diff_args, "--", *args.paths))
        untracked = paths_from(git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *args.paths))
        changed = sorted(staged | working | untracked)
        if not changed:
            print("No changed files in scope. Pass an earlier --base for committed changes.")
            return 2

        print(f"Base: {base}; scoped changed files: {len(changed)}")
        for name in changed:
            print(f"  {name}")

        failures = 0
        for cached in (False, True):
            check_args = ["diff"]
            if cached:
                check_args.append("--cached")
            result = git(root, *check_args, "--check", base, "--", *args.paths, check=False)
            if result.returncode:
                kind = "staged" if cached else "worktree"
                print(f"ERROR {kind} whitespace/conflicts:\n{result.stdout.decode(errors='replace')}"
                      f"{result.stderr.decode(errors='replace')}")
                failures += 1

        exports = public_utils(root)
        checked = 0
        for name in changed:
            path = root / name
            if path.is_symlink():
                print(f"NOTE {name}: symlink skipped")
                continue
            if path.is_file():
                data = path.read_bytes()
                if path.suffix in (".py", ".sh"):
                    failures += check_source(name, data, path.suffix, exports)
                    checked += 1
                if name in untracked and path.suffix in (".py", ".sh", ".md", ".yaml", ".yml", ".json"):
                    for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                        if line.endswith((" ", "\t")) or re.match(r"^(<<<<<<< |>>>>>>> )", line):
                            print(f"ERROR {name}:{number}: trailing whitespace or conflict marker")
                            failures += 1
            else:
                print(f"NOTE {name}: deleted or missing in worktree")

            if name in staged and name in unstaged and path.suffix in (".py", ".sh"):
                result = git(root, "show", f":{name}", check=False)
                if result.returncode:
                    print(f"ERROR {name}: cannot read staged content")
                    failures += 1
                elif not path.is_file() or result.stdout != path.read_bytes():
                    failures += check_source(f"{name} (staged)", result.stdout, path.suffix, exports)
                    checked += 1

        for target, reference in args.compare_scripts:
            failures += compare_scripts(root, target, reference)
        document_pairs = {tuple(pair) for pair in args.compare_docs}
        document_pairs.update(changed_readme_pairs(root, changed))
        for english, chinese in sorted(document_pairs):
            failures += compare_docs(root, english, chinese)
        print(f"Checked {checked} Python/shell versions; failures: {failures}")
        print("NOTE: inspect advisories and run task-specific numerical, distributed, validation, and resume checks as needed.")
        return int(failures > 0)
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
