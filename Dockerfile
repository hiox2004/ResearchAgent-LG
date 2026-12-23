# Dockerfile: a recipe that builds a container image holding the API server.
#
# Concept: an image vs. a container. The Dockerfile is the recipe; `docker build` bakes it
# into an image (a frozen snapshot of files and Python packages); `docker run` starts a
# container (a running instance of that image). Every container from one image starts identical.
#
# Concept: what is NOT in the image. Papers, the Qdrant index and eval runs are large and change
# often, so they are never baked in. They are mounted as a volume at run time (see the
# example at the bottom of this file). Secrets such as API keys come in as environment
# variables at run time too, never copied in with COPY.
#
# Build:   docker build -t research-agent .
# Run:     docker run --rm -p 8000:8000 -v "$PWD/data:/app/data" research-agent

# Concept: base image. `python:3.12-slim` is an official Python image on a small Debian base.
# "slim" leaves out compilers and docs, so the image is smaller and has less to attack.
# Pin a more specific tag (for example python:3.12.10-slim) if you need byte-identical rebuilds.
FROM python:3.12-slim

# Concept: environment flags. These are read by Python and by uv (the package tool):
#   PYTHONDONTWRITEBYTECODE  do not write .pyc files into the image
#   PYTHONUNBUFFERED         print logs immediately, so `docker logs` shows them live
#   UV_LINK_MODE=copy        copy packages instead of hard-linking (needed across layers)
#   UV_COMPILE_BYTECODE      precompile .pyc at install time so the first request is fast
#   UV_PYTHON_DOWNLOADS=never  use this image's Python only; never fetch another one
#   UV_NO_SYNC=1             `uv run` must not try to re-install packages at start-up, because
#                            the app user below cannot write to the root-owned .venv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_SYNC=1 \
    PATH="/app/.venv/bin:$PATH"

# Concept: installing uv by copying its binary from the official uv image. This is a
# multi-stage COPY: the uv binaries are taken from another image and nothing else from it.
# `latest` moves over time; pin a version tag (for example ghcr.io/astral-sh/uv:0.x.y) for
# fully reproducible builds. The lock file still pins every project dependency either way.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Concept: non-root user. If the server is compromised, the attacker only has the rights of
# this unprivileged account, not root inside the container. UID 10001 is an arbitrary
# high number that avoids clashing with system users.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app

# Concept: layer caching. Docker reuses a layer if its inputs did not change. Copying only the
# dependency files first, then installing, means editing source code does NOT re-download
# every library. `--no-install-project` installs dependencies without the project itself yet.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

# Now the code. This layer changes often, so it comes after the slow dependency install.
COPY src ./src
COPY scripts ./scripts

# Install the project itself (src/research_agent) into the same .venv. `--locked` makes the
# build fail if uv.lock does not match pyproject.toml, so the image always has the locked versions.
RUN uv sync --locked --no-dev

# Concept: a writable data folder for the app user. Papers, indexes and traces are written
# here at run time. Declaring it as VOLUME makes Docker create an anonymous volume if none is
# mounted, so data is not written into the container's writable layer by accident.
RUN mkdir -p /app/data && chown -R app:app /app/data
VOLUME ["/app/data"]

# From here on, every command (including the server) runs as the unprivileged user.
USER app

# Concept: EXPOSE documents the port the server listens on. It does not publish the port;
# that is the `-p 8000:8000` flag at `docker run` time.
EXPOSE 8000

# Concept: HEALTHCHECK. Docker runs this command periodically; if it fails several times in a
# row, the container is marked "unhealthy" (useful for orchestrators to restart it). It calls
# the server's /health endpoint with Python's built-in urllib, because python:3.12-slim has
# no curl. A non-zero exit (an exception) means unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Concept: CMD is the default command when the container starts; `docker run` can override it.
# `--host 0.0.0.0` makes the server reachable from outside the container. The default host,
# 127.0.0.1, would be reachable only from inside it, so the published port would not work.
CMD ["uv", "run", "python", "scripts/serve_api.py", "--host", "0.0.0.0", "--port", "8000"]
