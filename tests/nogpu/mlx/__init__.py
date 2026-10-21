# TERN_NO_GPU=1, and every test run on Linux, put this directory first on the path (tests/conftest.py), so MLX, which
# runs on a Mac's GPU, can't be imported: tests that need it skip themselves, in the test process and in the programs
# it starts.
raise ImportError("MLX is disabled for this test run (TERN_NO_GPU=1, or Linux: tests/conftest.py)")
