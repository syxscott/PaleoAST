# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    QT_QPA_PLATFORM=offscreen

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 \
        libgl1 \
        libxkbcommon0 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xinerama0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/paleoast
COPY . .
RUN python -m pip install --no-cache-dir ".[full,agent]" \
    && groupadd --gid 10001 paleoast \
    && useradd --uid 10001 --gid 10001 --create-home paleoast \
    && mkdir -p /projects \
    && chown 10001:10001 /projects

USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["paleoast-agent-mcp"]
