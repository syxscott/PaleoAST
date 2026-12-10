"""cx_Freeze build for the MSI installer.

Why a second tool: PyInstaller cannot produce an MSI, and an MSI is what makes
the program installable rather than merely runnable -- an entry under
Installed Apps, a Start Menu shortcut, an uninstaller, and a version the
Programs list can show. cx_Freeze emits both the frozen tree and the installer
from one description.

The frozen build uses the same base name as the PyInstaller one, because only
one of the two is shipped: cx_Freeze's tree is an intermediate for the MSI and
is deleted afterwards. Shipping both would mean two subtly different builds
under one name.

Version pin: cx_Freeze 8.x dropped numpy 1.x -- its numpy hook looks for
``numpy._core._exceptions``, a 2.x path -- and this environment is on 1.26.4.
7.2.2 is the release that still handles numpy 1.x.

Run:  python packaging/build_msi.py
"""

from __future__ import annotations

import importlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST = PROJECT_ROOT / "dist"

VERSION = "1.2.0"
PRODUCT_NAME = "PaleoAST"
ORG_NAME = "PaleoAST Development Team"
DESCRIPTION = (
    "PaleoAST -- Paleontological Advanced Statistical Toolkit. Multivariate, "
    "morphometric, phylogenetic and macroevolutionary analysis for "
    "paleontological data."
)

# Frozen into a temp directory rather than one under the project.
# bdist_msi re-visits the build tree to embed it, and on Windows that revisit
# reproducibly failed with
#   [Errno 13] Permission denied: ...\dist\PaleoAST-msi-build
# immediately after the last include was copied -- the tree cx_Freeze had just
# written and was still holding open, and which the scanner was still reading.
BUILD_DIR = Path(tempfile.gettempdir()) / "paleoast-msi-frozen"


def ensure_cx_freeze() -> None:
    probe = subprocess.run([sys.executable, "-c", "import cx_Freeze"], capture_output=True)
    if probe.returncode != 0:
        print("installing cx_Freeze...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "cx_Freeze==7.2.2"],
            check=True,
        )


_AGENT_API_PROBES = (
    ("mcp.server.fastmcp", ("FastMCP", "Context")),
    ("mcp.server.fastmcp.tools.base", ("Tool",)),
    ("mcp.server.fastmcp.exceptions", ("ToolError",)),
    ("mcp.server.auth.middleware.auth_context", ("get_access_token",)),
    ("mcp.server.transport_security", ("TransportSecuritySettings",)),
    ("mcp.server.auth.settings", ("AuthSettings",)),
    ("mcp.shared.exceptions", ("McpError",)),
    (
        "mcp.types",
        (
            "ToolAnnotations",
            "ClientCapabilities",
            "Completion",
            "ElicitationCapability",
            "FormElicitationCapability",
            "PromptReference",
            "ResourceTemplateReference",
            "RootsCapability",
            "SamplingCapability",
            "SamplingMessage",
            "TextContent",
        ),
    ),
    (
        "jwt",
        (
            "PyJWK",
            "get_unverified_header",
            "InvalidAlgorithmError",
            "InvalidKeyError",
            "decode",
            "InvalidTokenError",
        ),
    ),
)


def _agent_requirements() -> dict[str, Requirement]:
    payload = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    try:
        entries = payload["project"]["optional-dependencies"]["agent"]
    except KeyError as exc:
        raise RuntimeError("pyproject.toml does not declare the agent optional dependencies") from exc
    requirements: dict[str, Requirement] = {}
    for entry in entries:
        try:
            requirement = Requirement(entry)
        except ValueError as exc:
            raise RuntimeError(f"invalid agent dependency in pyproject.toml: {entry}") from exc
        requirements[requirement.name.lower()] = requirement
    missing = {"mcp", "pyjwt"} - requirements.keys()
    if missing:
        raise RuntimeError("agent optional dependencies are missing from pyproject.toml: " + ", ".join(sorted(missing)))
    return requirements


def _probe_agent_api(errors: list[str]) -> None:
    for module_name, symbols in _AGENT_API_PROBES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"{module_name} could not be imported: {exc}")
            continue
        for symbol in symbols:
            if not hasattr(module, symbol):
                errors.append(f"{module_name} is missing {symbol}")

    # MCP moved AccessToken between releases; the application deliberately
    # supports both locations, so the build probe must do the same.
    for module_name in ("mcp.types", "mcp.server.auth.provider"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, "AccessToken"):
            break
    else:
        errors.append("mcp AccessToken API is unavailable")


def ensure_agent_dependencies() -> None:
    errors: list[str] = []
    requirements = _agent_requirements()
    for key in ("mcp", "pyjwt"):
        requirement = requirements[key]
        try:
            installed_version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            errors.append(f"{requirement.name} is not installed")
            continue
        if not SpecifierSet(str(requirement.specifier)).contains(installed_version):
            errors.append(
                f"{requirement.name} {installed_version} does not satisfy {requirement.specifier} from pyproject.toml"
            )

    _probe_agent_api(errors)
    if errors:
        raise RuntimeError(
            "invalid optional Agent build dependencies:\n- "
            + "\n- ".join(errors)
            + "\nInstall them with: python -m pip install -e '.[agent]'"
        )


SETUP_TEMPLATE = """# Generated by packaging/build_msi.py -- edit that file, not this one.
#
# Self-contained on purpose: cx_Freeze execs this file, so it must not depend
# on a name defined by its generator. The sys.path entry is not optional
# either -- cx_Freeze's module finder walks the path itself, and without the
# project root it cannot import this project's own packages
# ("No module named 'visualization.r_export'").
import os
import shutil
import sys
import tempfile
from pathlib import Path

from cx_Freeze import Executable, setup

PROJECT_ROOT = {root!r}
if not os.path.isabs(PROJECT_ROOT):
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

VERSION = {version!r}
DIST_INFO_DIR = (
    Path(tempfile.gettempdir())
    / "paleoast-msi-dist-info"
    / ("paleoast-" + VERSION + ".dist-info")
)
if DIST_INFO_DIR.exists():
    shutil.rmtree(DIST_INFO_DIR)
DIST_INFO_DIR.mkdir(parents=True)
(DIST_INFO_DIR / "METADATA").write_text(
    "Metadata-Version: 2.1\\n"
    "Name: paleoast\\n"
    "Version: " + VERSION + "\\n",
    encoding="utf-8",
)

setup(
    name={product!r},
    version={version!r},
    description={description!r},
    long_description={description!r},
    author={author!r},
    license="MIT",
    url="https://github.com/syxscott/PaleoAST",
    options={{
        "build_exe": {{
            "build_exe": {build_dir!r},
            "packages": [
{package_lines}
            ],
            "includes": [
                "PyQt6", "numpy", "scipy", "pandas", "matplotlib", "psutil",
                # Reached only through a local import inside the main window,
                # so nothing in the module graph mentions them.
                "visualization.r_export",
                "visualization.r_render",
                "config.i18n.translations_en",
                "config.i18n.translations_zh",
            ],
            "include_files": [
                ("data", "data"),
                ("config/i18n", "config/i18n"),
                ("logo.png", "."),
                (str(DIST_INFO_DIR), DIST_INFO_DIR.name),
            ],
            # Same reasoning as the PyInstaller spec: none of these is imported
            # by the project, and the first build carried 680 MB of them.
            "excludes": [
                "tkinter", "pytest", "IPython", "notebook", "jupyter",
                "torch", "torchvision", "cv2", "polars",
                "_polars_runtime_32", "_polars_runtime_64",
                "bitsandbytes", "pyarrow", "tensorflow", "jax", "numba",
                "h5py", "nvidia", "triton",
            ],
            "optimize": 0,
        }},
        "bdist_msi": {{
            "upgrade_code": "{{8B4A5C71-1D6E-4E3B-9F27-6C1A2D5E7B03}}",
            "add_to_path": True,
            "initial_target_dir": r"\\\\Program Files\\\\PaleoAST",
        }},
    }},
    executables=[
        Executable(
            script=os.path.join(PROJECT_ROOT, "main.py"),
            base="Win32GUI",
            target_name="PaleoAST.exe",
            icon=os.path.join(PROJECT_ROOT, "logo.png"),
            shortcut_name="PaleoAST",
            shortcut_dir="DesktopFolder",
        ),
        Executable(
            script=os.path.join(PROJECT_ROOT, "packaging", "agent_entry.py"),
            target_name="paleoast-agent.exe",
        ),
        Executable(
            script=os.path.join(PROJECT_ROOT, "packaging", "mcp_entry.py"),
            target_name="paleoast-agent-mcp.exe",
        ),
    ],
)
"""


def declared_packages() -> list[str]:
    """The packages the wheel ships, read from ``pyproject.toml``.

    This list used to be written out by hand here, and it had drifted:
    ``plugins``, ``presets``, ``reporting``, ``state_machine``, ``hpc`` and
    ``morpho3d`` were all missing, so the frozen tree could be missing
    packages the application imports at start-up.  The wheel's own list
    is the source of truth, and reading it here means the two cannot
    drift apart again.

    Keep this parser dependency-free so packaging can run under any build
    Python; the one list is read with a regex over the ``include = [...]`` block.
    That block is a flat list of quoted strings, so this is safe; if the
    format ever changes, the parse fails loudly rather than quietly
    producing a short list.
    """
    text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    marker = "[tool.setuptools.packages.find]"
    if marker not in text:
        raise RuntimeError(f"{marker} not found in pyproject.toml")
    section = text[text.index(marker) :]
    # Bound the section to this table: the file has later tables with
    # their own ``include`` keys.
    end = section.find("\n[", 1)
    if end != -1:
        section = section[:end]
    # Read the ``include = [...]`` list itself.  Searching for the key
    # rather than for the first bracket matters: the comment above the
    # list mentions a package that was renamed away, and a looser parse
    # picked that name up out of the prose.
    match = re.search(r"include\s*=\s*\[(.*?)\]", section, re.S)
    if match is None:
        raise RuntimeError("could not find the include list in pyproject.toml")
    # Strip comments before matching: the list carries a comment that
    # names a package which was renamed away, and a looser parse picked
    # that name up out of the prose.
    block = "\n".join(line.split("#", 1)[0] for line in match.group(1).splitlines())
    packages = re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)\*"', block)
    if not packages:
        raise RuntimeError("could not read the package list from pyproject.toml")
    return sorted(packages)


def write_setup() -> Path:
    target = PROJECT_ROOT / "packaging" / "cx_freeze_setup.py"
    package_lines = "\n".join(f'                "{name}",' for name in declared_packages())
    target.write_text(
        SETUP_TEMPLATE.format(
            root=str(PROJECT_ROOT),
            product=PRODUCT_NAME,
            version=VERSION,
            description=DESCRIPTION,
            author=ORG_NAME,
            build_dir=str(BUILD_DIR),
            package_lines=package_lines,
        ),
        encoding="utf-8",
    )
    return target


def main() -> int:
    try:
        ensure_agent_dependencies()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    ensure_cx_freeze()
    setup_py = write_setup()
    print(f"cx_Freeze setup: {setup_py}")
    print(f"frozen tree:    {BUILD_DIR}")

    for stale in (BUILD_DIR,):
        if stale.exists():
            shutil.rmtree(stale, ignore_errors=True)
    for old in DIST.glob("*.msi"):
        old.unlink()

    print("building the MSI (freezing, then compiling)...")
    result = subprocess.run([sys.executable, str(setup_py), "bdist_msi"], cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print("MSI build failed")
        return 1

    built = sorted(DIST.glob("*.msi"))
    if not built:
        print("bdist_msi reported success but produced no .msi")
        return 1
    for msi in built:
        print(f"  {msi}  {msi.stat().st_size / 1024 / 1024:.1f} MB")
    # The frozen tree is an intermediate for the MSI, not a deliverable.
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
