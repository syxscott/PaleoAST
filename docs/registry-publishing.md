# Publishing PaleoAST Agent to the MCP Registry

This document describes how the PaleoAST Agent would be published to the
[official MCP Registry](https://modelcontextprotocol.io/registry). **Nothing in
this repository is published automatically.** Publishing requires an explicit
user decision, a public URL, and namespace verification, all of which are out of
scope for the code changes in this batch.

> **Warning: do not publish without user approval and a public URL.**
> Publishing makes a server listing publicly discoverable and long-lived. Do not
> run `mcp-publisher publish` (or any registry upload) until the user has
> explicitly approved the release *and* a stable public HTTPS URL for the
> `streamable-http` remote is available. The placeholder URL in
> `server.json` is not a public endpoint.

## server.json

`server.json` at the repository root is the registry metadata template. It is
validated by the test suite but is not itself a published artifact.

- `name` uses the reverse-DNS namespace `io.github.syxscott/paleoast`. The
  registry verifies control of the namespace at publish time using your
  authenticated identity.
- `version` mirrors `pyproject.toml` (`[project].version`).
- `remotes` declares a `streamable-http` remote. The URL is a placeholder and
  must be replaced with the real public endpoint before publishing.
- No secrets, tokens, or credentials may appear in this file.

## Official publishing steps

The following steps are informational only. Perform them only after the warning
above is satisfied.

1. **Prepare a public remote.** Deploy the slim agent container (see
   `deploy/Dockerfile.agent`) behind a public HTTPS endpoint that terminates at
   the `/mcp` path of the streamable-http transport. A remote server MUST be
   publicly reachable at the URL declared in `server.json`.
2. **Replace the placeholder URL.** Set the `remotes[0].url` value in
   `server.json` to the real public HTTPS URL, and bump `version` together with
   `pyproject.toml`.
3. **Install the publisher CLI.** The official `mcp-publisher` CLI is
   distributed as a Homebrew formula and as prebuilt binaries on the
   [registry GitHub releases](https://github.com/modelcontextprotocol/registry/releases)
   page (there is no npm package). On macOS/Linux: `brew install mcp-publisher`.
   Otherwise download the matching archive for your platform from the releases
   page, or build it from source with `make publisher`.
4. **Sign in.** `mcp-publisher login` and authenticate with GitHub, DNS, or
   HTTP ownership verification.
5. **Publish.** `mcp-publisher publish` from the directory containing
   `server.json`.
6. **Verify.** Confirm the listing appears in the registry and that clients can
   connect to the remote URL.

## Namespace verification

The registry verifies that you control the namespace in `name` using your
authentication method. It does **not** verify that you control the remote URL,
regardless of authentication method:

- GitHub authentication for `io.github.syxscott/paleoast` proves control of the
  `syxscott` GitHub account, not of the domain serving the remote URL.
- DNS or HTTP authentication for `com.example/paleoast` proves control of
  `example.com`, but the registry does not check that the remote URL lives on
  that domain.

If the remote URL is on a domain you control, prefer DNS or HTTP authentication
so the server name and the remote URL belong to the same publisher.

## Remote URL requirements

- The remote MUST be publicly accessible at the declared URL.
- Use the `streamable-http` transport. The `sse` transport is deprecated and
  should only be published to support existing clients.
- The URL must be an absolute HTTPS URL without credentials, query, or fragment.
- Multiple server names may reference the same remote URL; consumers should
  identify records by server name and version, not by URL.

## MCPB assessment (deferred)

The [MCP Bundle (MCPB)](https://github.com/modelcontextprotocol/mcpb)
format packages a server together with a portable runtime so a host can run it
without a preinstalled interpreter. PaleoAST is **not** a candidate for MCPB at
this time, and this is a deliberate deferral rather than an oversight:

- PaleoAST depends on the Python scientific stack (NumPy, SciPy, pandas,
  matplotlib, and analysis plugins that pull in scikit-learn and statsmodels).
  These are large, platform-specific binary wheels.
- There is no portable Python runtime that bundles this stack for Windows,
  macOS, and Linux in a single artifact that MCPB hosts can consume.
- The distributed form that already works is the PyInstaller-frozen desktop
  application and the slim container image; MCPB would duplicate that effort
  without a supported runtime to bundle.

Revisit MCPB only if the upstream scientific stack publishes a portable runtime
that the registry hosts support.
