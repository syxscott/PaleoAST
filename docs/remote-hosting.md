# Remote hosting for the PaleoAST MCP server

The PaleoAST MCP server (`paleoast-agent-mcp`) can serve a project over
Streamable HTTP or SSE for remote clients. The built-in listener can serve
plain HTTP or TLS (`--tls-cert`/`--tls-key`). If you do not enable listener TLS,
every public deployment must put TLS in front of it.

> **Warning: do not expose plain HTTP publicly.**
> Never bind the server to a public interface or publish a plain-HTTP URL to the
> Internet. Terminate TLS at a trusted reverse proxy (nginx, a cloud load
> balancer) or with `--tls-cert`/`--tls-key`, and require a Bearer token or
> OIDC. Keep plain HTTP on a trusted private network or loopback only.

## 1. Slim image build

The Agent-only image omits the Qt desktop stack. Build it from the repository
root:

```bash
docker build -f deploy/Dockerfile.agent -t paleoast-agent-mcp:dev .
```

The image runs as a non-root user, installs the `[agent]` extra with the
analysis stack (numpy, scipy, matplotlib, scikit-learn, statsmodels), and
exposes port 8000 with a `/healthz` check. Do not bake a token into the image.

## 2. Run the container

Mount the project, pass the token and public URL at runtime, and keep the
container on loopback unless a reverse proxy sits in front:

```bash
docker run --rm -p 127.0.0.1:8765:8000 \
  -e PALEOAST_MCP_TOKEN=replace-with-a-random-secret \
  -v /host/path/to/project:/projects/default:ro \
  paleoast-agent-mcp:dev \
  --project /projects/default --transport streamable-http \
  --host 0.0.0.0 --port 8000 \
  --public-url https://paleoast.example/mcp \
  --allowed-host paleoast.example
```

`PALEOAST_MCP_TOKEN` is the preferred way to set the static Bearer token;
`--auth-token` can leak the token through process listings. A non-loopback
bind requires an authentication source (a static token **or** an OIDC issuer)
plus at least one `--allowed-host` value.

## 3. Public URL and Host allowlist

Set `--public-url` to the absolute HTTPS URL clients actually use (for
example `https://paleoast.example/mcp`). That URL is advertised in the
protected-resource metadata. Set `--allowed-host` to the public Host and
repeat `--allowed-origin` for browser origins. Without `--public-url`, a
wildcard bind disables metadata discovery and 401 responses omit
`resource_metadata`.

## 4. TLS

Terminate TLS either at the listener or at a reverse proxy:

- **Listener TLS:** pass `--tls-cert /path/cert.pem --tls-key /path/key.pem`.
- **Reverse proxy TLS:** keep the listener on loopback and let nginx (below)
  own the certificate.

## 5. nginx reverse proxy

`deploy/nginx.conf.example` is a standalone, TLS-ready template. Point
`proxy_pass` at the loopback listener and forward the Host header:

```nginx
location = /mcp {
    proxy_pass http://paleoast_agent_mcp;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1:8765;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
}
```

Add your `ssl_certificate`/`ssl_certificate_key` directives in the
`server` block; the example intentionally ships without a certificate.

## 6. systemd

`deploy/paleoast-agent-mcp.service` is a hardened unit that runs as the
`paleoast` user on loopback, reads secrets from `-/etc/paleoast-agent.env`,
and never passes a token on the command line:

```bash
sudo cp deploy/paleoast-agent-mcp.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now paleoast-agent-mcp
```

Put `PALEOAST_MCP_TOKEN=...` in `/etc/paleoast-agent.env` with mode `0600`.

## 7. Health and metrics

HTTP listeners expose an unauthenticated liveness endpoint at `/healthz` and
Prometheus counters at `/metrics` (override with `--metrics-path`). Health and
metrics routes are not rate limited. The limiter and counters are
process-local, so use a proxy or an external metrics stack for multi-process
deployments. `--rate-limit N` enables a per-client-IP token bucket of N
requests/minute; `--rate-limit-burst` controls the burst size.

## 8. OIDC note

For identity-based access, configure an issuer and audience instead of a static
token:

```bash
paleoast-agent-mcp --project /projects/default --transport streamable-http \
  --host 0.0.0.0 --port 8000 --public-url https://paleoast.example/mcp \
  --allowed-host paleoast.example \
  --oidc-issuer https://idp.example/realms/paleoast \
  --oidc-audience paleoast-agent --oidc-scope analysis:read
```

The verifier accepts asymmetric JWT algorithms only, validates
issuer/audience/expiry/not-before, caches and rotates JWKS on unknown `kid`,
and enforces required scopes. Issuer and JWKS URLs must use HTTPS except on
loopback hosts.

## 9. Checklist

- [ ] TLS terminates at nginx or the listener; no plain HTTP is public.
- [ ] `PALEOAST_MCP_TOKEN` is set at runtime and never committed or baked in.
- [ ] `--public-url` and `--allowed-host` match the public endpoint.
- [ ] `/healthz` is reachable; `/metrics` is scraped by your stack.
- [ ] The container or service runs as a non-root user on loopback.
