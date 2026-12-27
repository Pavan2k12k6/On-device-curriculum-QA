#!/usr/bin/env python3
"""Download the local model once (then everything runs offline).

Model: Qwen2.5-0.5B-Instruct, GGUF Q4_K_M quantisation (~400 MB).
0.5B parameters -- well under the 4B limit in the brief. Open weights
(Apache 2.0) from Qwen on Hugging Face. No API key, no cloud calls
at answer time.
"""
import os
import urllib.request

URL = ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/"
       "resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf")
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.exists(DEST) and os.path.getsize(DEST) > 100_000_000:
        print(f"Model already present: {DEST}")
        return
    print(f"Downloading {URL}\n -> {DEST}")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Done: {os.path.getsize(DEST) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
