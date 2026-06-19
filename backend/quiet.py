"""Suppress noisy library logs in terminal (HF, transformers, Streamlit watcher)."""

from __future__ import annotations

import logging
import os
import warnings


def configure_quiet_terminal() -> None:
    """Call once at process start before heavy imports."""
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TQDM_DISABLE", "1")

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    for name in (
        "streamlit.watcher",
        "streamlit.runtime",
        "transformers",
        "sentence_transformers",
        "huggingface_hub",
        "chromadb",
        "urllib3",
        "httpx",
        "google_genai",
        "langchain",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)
