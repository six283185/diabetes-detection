FROM python:3.10-bookworm AS jupyter

RUN --mount=type=cache,target=/var/cache/apt/archives \
  apt-get update

RUN useradd -d /home -G sudo anon && \
  mkdir -p ~anon/.cache/pip && \
  chown -R anon:anon ~anon

RUN --mount=type=cache,target=/var/cache/apt/archives \
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && \
  apt-get install -y nodejs

RUN --mount=type=cache,target=/root/.npm/_cacache \
  npm install -g pyright

RUN --mount=type=cache,target=/home/.cache/pip \
  chown -R anon:anon /home/.cache

USER anon
WORKDIR /project

RUN python -m venv venv

RUN --mount=type=cache,target=/home/.cache/pip \
  . venv/bin/activate && pip install \
  jupyter jupyter_server_terminals \
  jupyterlab-lsp pyright

RUN mkdir -p ~/.jupyter

EXPOSE 8888

CMD [ "bash", "-c", ". venv/bin/activate && jupyter notebook --no-browser --ip 0.0.0.0" ]


FROM jupyter AS project

COPY requirements.txt .

RUN --mount=type=cache,target=/home/.cache/pip \
  . venv/bin/activate && \
  pip install -r requirements.txt
