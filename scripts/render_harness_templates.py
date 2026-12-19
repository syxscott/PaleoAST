"""Render the harness templates with a real project path.

The static templates carry the placeholder ``C:/path/to/paleoast-project``.
Replace it with an absolute project path and write the result to
``build/harness-rendered/`` so a release never ships the placeholder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

PLACEHOLDER = "C:/path/to/paleoast-project"
RENDER_SUFFIXES = frozenset({".json", ".toml", ".md"})
_SKIP_NAMES = frozenset({"MANIFEST.json", "__init__.py"})


class HarnessRenderError(RuntimeError):
    """Raised when the templates cannot be rendered."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _validate(relative: Path, text: str) -> None:
    if relative.suffix == ".json":
        json.loads(text)
    elif relative.suffix == ".toml":
        tomllib.loads(text)


def render(source: Path, project: Path | str, output: Path) -> dict[str, Any]:
    """Copy ``source`` into ``output``, replacing the placeholder path.

    Returns a summary with the number of files written and how many carried
    the placeholder.
    """

    source = Path(source)
    output = Path(output)
    if not source.is_dir():
        raise HarnessRenderError(f"harness templates are missing: {source}")
    real_path = Path(project).expanduser().resolve().as_posix()
    written = 0
    replaced = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.name in _SKIP_NAMES:
            continue
        relative = path.relative_to(source)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in RENDER_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            if PLACEHOLDER in text:
                text = text.replace(PLACEHOLDER, real_path)
                replaced += 1
            _validate(relative, text)
            target.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(path, target)
        written += 1
    return {"output": str(output), "project": real_path, "files": written, "replaced": replaced}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render harness templates with a real project path.")
    parser.add_argument("--project", type=Path, required=True, help="Absolute path of the exported project")
    parser.add_argument(
        "--source",
        type=Path,
        default=_repo_root() / "harness",
        help="Template tree to render (default: the repository harness/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_repo_root() / "build" / "harness-rendered",
        help="Destination directory (default: build/harness-rendered)",
    )
    args = parser.parse_args(argv)
    try:
        summary = render(args.source, args.project, args.output)
    except (HarnessRenderError, OSError, ValueError) as exc:
        print(f"render_harness_templates: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
