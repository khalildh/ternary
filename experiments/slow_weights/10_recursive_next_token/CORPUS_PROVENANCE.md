# Data provenance (recursive_next_token)
| file | work | URL | sha256 (downloaded 2026-11-07) |
|---|---|---|---|
| pg1342.txt | J. Austen, *Pride and Prejudice* (eBook #1342) | https://www.gutenberg.org/cache/epub/1342/pg1342.txt | 3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75 |
| pg1661.txt | A. C. Doyle, *The Adventures of Sherlock Holmes* (eBook #1661) | https://www.gutenberg.org/cache/epub/1661/pg1661.txt | 922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0 |

- **License:** both are public domain in the USA and distributed under the Project Gutenberg License. They are **not committed**; `fetch_data.py` downloads them.
- **Preprocessing:** `prepare_data.py` (body between the `*** START OF` / `*** END OF` lines; lowercase; a–z, whitespace→space, other→27).
- **Splits:** the token-split sizes and sha256 values are in `data_meta.json`, which the script rewrites byte-identically when the inputs match.
- **Not committed:** `tokens.npz` (derived) and `data_raw/`.
