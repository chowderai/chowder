"""Configure explicit private-staging or anonymous CI artifact access.

Private staging fails without HF_TOKEN. Anonymous qualification uses fresh caches,
disables dotenv/implicit Hub credentials and clears local runtime overrides. This
helper never downloads artifacts or changes repository/bucket visibility.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from pathlib import Path


def settings(mode: str, environ: Mapping[str, str], cache_root: Path | None) -> dict[str, str]:
    if mode == "private-staging":
        token = environ.get("HF_TOKEN", "").strip()
        if not token:
            raise ValueError("private-staging requires HF_TOKEN; anonymous access must be explicit")
        values = {"CHOWDER_CI_ARTIFACT_ACCESS": mode, "HF_TOKEN": token}
    elif mode == "anonymous":
        if cache_root is None:
            raise ValueError("anonymous access requires a fresh cache root")
        cache_root = cache_root.expanduser().resolve()
        if cache_root.exists():
            raise ValueError("anonymous cache root must not already exist")
        values = {
            "CHOWDER_CI_ARTIFACT_ACCESS": mode,
            "HF_TOKEN": "",
            "HUGGING_FACE_HUB_TOKEN": "",
            "HUGGINGFACEHUB_API_TOKEN": "",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTHON_DOTENV_DISABLED": "1",
            "HF_HOME": str(cache_root / "huggingface"),
            "HF_TOKEN_PATH": str(cache_root / "huggingface/token"),
            "HF_HUB_CACHE": str(cache_root / "huggingface/hub"),
            "HUGGINGFACE_HUB_CACHE": str(cache_root / "huggingface/hub"),
            "HF_ASSETS_CACHE": str(cache_root / "huggingface/assets"),
            "HUGGINGFACE_ASSETS_CACHE": str(cache_root / "huggingface/assets"),
            "HF_XET_CACHE": str(cache_root / "huggingface/xet"),
            # Hub's own staging flag overrides its token/cache paths after parsing.
            "HUGGINGFACE_CO_STAGING": "0",
            "HF_ENDPOINT": "https://huggingface.co",
            "CHOWDER_MODEL_CACHE_DIR": str(cache_root / "chowder/models"),
            "CHOWDER_CACHE_DIR": str(cache_root / "chowder/results"),
            "CHOWDER_ARTIFACT_SOURCE": "",
            "CHOWDER_LLAMA_SERVER_BIN": "",
            "CHOWDER_WHISPER_RUNTIME_DIR": "",
            "GGML_BACKEND_PATH": "",
        }
    else:
        raise ValueError(f"Unknown artifact access mode: {mode}")
    if any("\n" in value or "\r" in value for value in values.values()):
        raise ValueError("Artifact environment values must be single-line")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("private-staging", "anonymous"), default="private-staging"
    )
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--append", action="store_true", help="Append to GitHub's GITHUB_ENV file")
    parser.add_argument(
        "--load-dotenv", action="store_true", help="Load local credentials for staging"
    )
    args = parser.parse_args()
    if args.load_dotenv and args.mode == "private-staging":
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    try:
        values = settings(args.mode, os.environ, args.cache_root)
    except ValueError as error:
        parser.error(str(error))
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if args.append else os.O_EXCL)
    fd = os.open(args.output, flags, 0o600)
    with os.fdopen(fd, "a" if args.append else "w") as output:
        for name, value in values.items():
            output.write(f"{name}={value}\n")
    print(f"Configured {args.mode} artifact access")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
