"""Download the model (private HF repo: needs HF_TOKEN) and the TinyStories validation text.

Python, not tern: Hugging Face downloads (CLAUDE.md)."""
import urllib.request
from huggingface_hub import snapshot_download
from paths import MODEL, VALID

snapshot_download("loveofdoing/tern-int-hybrid-95m-tinystories", local_dir=MODEL,
                  allow_patterns=["*.py", "*.json", "*.md", "model.safetensors"])
if not VALID.exists():
    VALID.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt", VALID)
print(MODEL, VALID)
