# AGENTS.md

Rules for anyone (human or agent) changing this repository. They exist because
each one corresponds to a bug that already shipped.

## CLI output contract

`paleoast-agent` is both a human tool and a script target, so its output has
two layers that must not drift:

- **Default: one JSON object.** Success on stdout, errors and skip notices on
  stderr. Exit codes: `0` ok, `1` runtime failure, `2` argument error.
  Exception: `verify-client` returns `0` even when the handshake fails; the
  failure is reported as `{"verified": false, "error": {...}}`. Scripts must
  read `verified`, not the exit code.
- **`--human`: plain text, same exit codes.** One line per item, no braces.

When you add a command that accepts `--human`:

1. Add a renderer to `HUMAN_RENDERERS` in `paleoast_agent/cli.py`. A command
   without a renderer raises `KeyError` at runtime; the contract test fails
   first.
2. Make the result self-describing. `verify-client` used to omit `client`,
   which printed `failed None: {...}`. Every result the renderer reads must be
   a field the producer actually sets, preferably via a `TypedDict`
   (`harness.VerifyResult` is the model).
3. Add cases to `tests/paleoast_agent/test_cli_contract.py`. The matrix is
   command x {default, --human} x {success, failure}. Human output must not
   contain `{`, `None`, or a dict repr.
4. Document new error codes in `docs/harness-errors.md`; the test suite fails
   if a documented code is not raised anywhere in the source.

Do not change an existing JSON key or exit code without a release note. Add
fields instead.

## Documentation

- `docs/harnesses.md` is a decision page: client table with a **Project scope**
  column, one setup command, the three-command split. It must not repeat the
  five-step tutorials.
- `docs/harnesses/<client>.md` is the only tutorial source. Each page keeps
  the five numbered steps and a Chinese summary at the top with config path,
  setup command, verify command, and the first prompt.
- `docs/harness-errors.md` is the single error-code table.
- `tests/paleoast_agent/test_harness_assets.py` enforces the structure above.
  If you add a client, update the table, the guide, the Chinese summary, and
  the test list in the same commit.
- `harness/` is the source tree; `paleoast_agent/harness_templates/` is a
  byte-for-byte copy that ships in the wheel. After any change under `harness/`:

  ```bash
  python -B scripts/collect_harness.py --destination paleoast_agent/harness_templates
  ```

  `test_packaging.py` fails until they match. Do not use
  `scripts/render_harness_templates.py` for this: it substitutes a real project
  path and is only for release builds (`build/` is gitignored).

## Verification

Use the conda `dev` interpreter for every Python command in this repository:

```powershell
$py = "D:\Program Files\ananconda3\envs\dev\python.exe"
```

Before committing:

```bash
python -m ruff check paleoast_agent tests/paleoast_agent tests/views tests/controllers scripts
python -m ruff format --check paleoast_agent tests/paleoast_agent tests/views tests/controllers scripts
python -m mypy --config-file pyproject.toml paleoast_agent/ views/ui_main_window.py
python -m pytest tests/paleoast_agent -o addopts='' -p no:cacheprovider --tb=short -q
```

Tests that depend on wall-clock timing are flaky on CI. Prefer a delay derived
from the timeout the code under test passes in, not a `threading.Timer`.

## Boundaries

- Never print or commit tokens, `agent-bridge.json` contents, or user config
  beyond the generated entry.
- The GUI keeps the approval decision. `patch_request_apply` queues; it never
  applies.
- `--read-only`, project-root containment, and audit hashing are invariants;
  change them only with a dedicated review.
