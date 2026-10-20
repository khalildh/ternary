# TERN_NO_GPU=1 puts this directory first on the path (tests/conftest.py), so MLX, which runs on the GPU, can't be
# imported: tests that need it skip themselves, in the test process and in the programs it starts.
raise ImportError("TERN_NO_GPU=1: MLX is disabled for this test run (tests/conftest.py)")
