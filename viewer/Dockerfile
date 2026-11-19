FROM python:3.11.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends clang && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.2.6
RUN useradd -m -u 1000 viewer
WORKDIR /app
COPY --chown=viewer:viewer tfs /app/tfs
COPY --chown=viewer:viewer tern /app/tern
COPY --chown=viewer:viewer ternary /app/ternary
COPY --chown=viewer:viewer viewer /app/viewer
RUN mkdir /app/build && chown viewer:viewer /app/build
USER viewer
ENV TERN_DEVICE=cpu TERN_NO_GPU=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
EXPOSE 7860
CMD ["python", "viewer/server.py", "--host", "0.0.0.0", "--port", "7860"]
