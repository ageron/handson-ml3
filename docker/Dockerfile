# The CPU image is based on Python's official image. For the GPU image, use
# TensorFlow's official GPU image, which already includes the right versions of
# the CUDA libraries: --build-arg BASE_IMAGE=tensorflow/tensorflow:2.14.0-gpu
ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        graphviz \
        sudo \
        unzip \
    && rm -rf /var/lib/apt/lists/*

# Install the protobuf compiler, used in chapter 13 (same version as in the
# notebook: the one from apt-get may be too old)
RUN ARCH=$(uname -m | sed 's/aarch64/aarch_64/') \
    && PB_REL=https://github.com/protocolbuffers/protobuf/releases \
    && curl -fsSL -o /tmp/protoc.zip \
        ${PB_REL}/download/v25.1/protoc-25.1-linux-${ARCH}.zip \
    && unzip -q /tmp/protoc.zip -d /usr/local \
    && chmod -R a+rX /usr/local/bin/protoc /usr/local/include/google \
    && rm /tmp/protoc.zip

# Swig must be installed first, as it's needed to build Box2D. TensorFlow's
# version must match the GPU base image. PyTorch and Accelerate are only used at
# the end of chapter 16, so the CPU version of PyTorch is enough.
COPY requirements.txt /tmp/
RUN pip install -q --no-cache-dir "swig~=4.1.1" \
    && pip install -q --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements.txt \
        "tensorflow==2.14.0" "torch==2.2.2" "accelerate~=0.25.0" \
    && rm /tmp/requirements.txt

WORKDIR /content

# The config below enables diffing notebooks with nbdiff (and nbdiff support
# in git diff command) after connecting to the container by "make exec" (or
# "docker-compose exec handson-ml3 bash")
#       You may also try running:
#         nbdiff NOTEBOOK_NAME.ipynb
#       to get nbdiff between checkpointed version and current version of the
# given notebook.
RUN git-nbdiffdriver config --enable --global \
    && git config --global --add safe.directory /content

# INFO: Optionally uncomment any (one) of the following RUN commands below to ignore either
#       metadata or details in nbdiff within git diff
#RUN git config --global diff.jupyternotebook.command 'git-nbdiffdriver diff --ignore-metadata'
RUN git config --global diff.jupyternotebook.command 'git-nbdiffdriver diff --ignore-details'

COPY docker/bashrc.bash /tmp/
RUN cat /tmp/bashrc.bash >> /root/.bashrc \
    && echo 'export PATH="/content/docker/bin:$PATH"' >> /root/.bashrc \
    && rm /tmp/bashrc.bash

# Let Jupyter run as root. Also make this image work with older versions of
# docker-compose.yml, which use different paths for Jupyter and the notebooks.
RUN mkdir -p /root/.jupyter /home/devel /opt/conda/envs/homl3 \
    && echo "c.ServerApp.allow_root = True" \
        > /root/.jupyter/jupyter_server_config.py \
    && ln -s "$(dirname "$(which jupyter)")" /opt/conda/envs/homl3/bin \
    && ln -s /content /home/devel/handson-ml3

# INFO: Uncomment lines below to enable automatic save of python-only and html-only
#       exports alongside the notebook
#COPY docker/jupyter_notebook_config.py /tmp/
#RUN cat /tmp/jupyter_notebook_config.py >> /root/.jupyter/jupyter_server_config.py

# INFO: Uncomment the RUN command below to disable git diff paging
#RUN git config --global core.pager ''

EXPOSE 8888 6006
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
