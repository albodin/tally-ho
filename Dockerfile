# tally-ho monolith: ingest + tracker + predictor + notifier.
# Pinned by digest (multi-arch index) for reproducible builds; Dependabot bumps it.
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS base

# System libs for rasterio (DEM) and cfgrib/eccodes (reading GFS GRIB).
# rasterio ships GDAL in its manylinux wheel, but that GDAL still dlopen()s a few
# host libs (libexpat) that python:*-slim omits - without them `import rasterio`
# fails and DEM termination silently degrades to flat ground. eccodes is for cfgrib.
# tzdata gives zoneinfo the IANA database so the `TZ` env var (set in
# docker-compose) resolves to a real zone for human-facing times; slim omits it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libeccodes0 \
        libexpat1 \
        ca-certificates \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Third-party deps (incl. setuptools/wheel for the local builds below) from the
# hash-pinned lock: every artifact is verified, nothing floats. Regenerate with
# the command at the top of requirements/docker.txt.
COPY requirements/docker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY pyproject.toml README.md ./
COPY predictor ./predictor
COPY src ./src

# The two local packages, with no dependency resolution: `windfall` and
# `tallyho` are also (unrelated) package names on PyPI, so nothing may be
# fetched by name here. `pip check` fails the build if the lock is incomplete.
RUN pip install --no-cache-dir --no-deps --no-build-isolation ./predictor . \
    && pip check

# Default runtime user. The container starts as root; the entrypoint fixes
# bind-mount ownership and drops to PUID:PGID (default 10001). A compose
# `user:` override skips all that and runs non-root directly.
RUN useradd --create-home --uid 10001 tallyho \
    && mkdir -p /data /dem /gfs /hrrr \
    && chown -R tallyho /data /dem /gfs /hrrr
COPY scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Neither setpriv nor a compose `user:` override sets a usable HOME, which
# herbie needs for its import-time config; pin it somewhere any uid can write.
# The file is throwaway - every herbie call passes save_dir explicitly.
ENV HOME=/tmp

ENV TALLYHO_CONFIG=/data/config.toml \
    TALLYHO_DB_PATH=/data/tallyho.db \
    TALLYHO_HEALTH_FILE=/data/heartbeat \
    TALLYHO_DEM_PATH=/dem \
    TALLYHO_GFS_PATH=/gfs \
    TALLYHO_HRRR_PATH=/hrrr \
    TALLYHO_WEB_HOST=0.0.0.0

# The dashboard / onboarding UI is served in-process by `tallyho run`.
EXPOSE 8080

# Healthcheck: last frame must be recent.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["tallyho", "health"]

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["run"]
