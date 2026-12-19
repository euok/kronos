FROM python:3.11.13-slim-bookworm AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 kronos \
    && useradd --uid 10001 --gid kronos --create-home --shell /usr/sbin/nologin kronos

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/requirements.txt

COPY --chown=10001:10001 . /app
RUN mkdir -p /app/runs /app/audit \
    && chown -R 10001:10001 /app/runs /app/audit

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "console.api"]

FROM node:22.16.0-alpine3.21 AS ui-build
WORKDIR /build

COPY console/openapi.json ./console/openapi.json
COPY console/ui/package.json console/ui/package-lock.json ./console/ui/
WORKDIR /build/console/ui
RUN npm ci
COPY console/ui/ ./
RUN npm run api:generate && npm run build

FROM nginxinc/nginx-unprivileged:1.28.0-alpine AS ui
COPY --from=ui-build --chown=101:101 /build/console/ui/dist /usr/share/nginx/html
COPY --chown=101:101 console/ui/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 8080
