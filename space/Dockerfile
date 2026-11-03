# The Space's image (docs/hf_space.md): tern's x86-64 Linux target builds the decoder, the chat harness serves it.
# Build context: the directory space/make_space.py assembles (the Space repository).
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        clang libsimde-dev python3 python3-venv ca-certificates && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir \
        "numpy>=2.0" "tokenizers>=0.20" "huggingface_hub>=0.30"
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/home/ubuntu

# ubuntu:24.04's user 1000 (the uid Spaces run as)
WORKDIR /app
RUN chown ubuntu:ubuntu /app
USER ubuntu
COPY --chown=ubuntu:ubuntu . /app

# the decoder and the slim checkpoint's unpacker, native x86-64 (compiler.py's ARM64 assembly through tern/x86.py; the
# runtime picks its VNNI / AVX2 kernels at run time, docs/linux.md "x86 kernels")
RUN mkdir -p bin && TERN_COMPILER=python python -m tern.compiler examples/hybrid_int_gen.tern -o bin/hybrid_int_gen && \
    TERN_COMPILER=python python -m tern.compiler examples/slim_ckpt.tern -o bin/slim_ckpt

ENV TERN_THREADS=2 TERN_DEVICE=cpu TMAX=2048 MAX_NEW=256 PORT=7860
EXPOSE 7860
CMD ["python", "space/app.py"]
