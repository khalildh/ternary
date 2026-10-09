"""Fix the default random seed for the whole suite (TERN_SEED, docs/LANGUAGE.md "Random"), so a
program that draws random numbers without calling rand_seed (a test, a docs example) prints the
same in the interpreter and compiled code, and on every run. Tests of the OS-seeded default
remove the variable themselves."""

import os

os.environ.setdefault("TERN_SEED", "0")
