"""Download a processed Adaption dataset as JSONL using the local OpenCode MCP credential.

Usage:
    python scripts/fetch_adaption.py DATASET_ID OUTPUT_PATH

The API key is read from the OpenCode config into memory and never printed or stored.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys

import requests

CONFIG_CANDIDATES = [
    pathlib.Path.home() / ".config" / "opencode" / "opencode.jsonc",
]
BASE = "https://api.prod.adaptionlabs.ai/api/v1/datasets/{}/download"


def load_adaption_key() -> str:
    env_key = os.environ.get("ADAPTION_API_KEY", "").strip()
    if env_key:
        return env_key
    for path in CONFIG_CANDIDATES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # Find the Authorization header belonging to the adaption MCP server block.
        idx = text.find('"adaption"')
        if idx < 0:
            continue
        block = text[idx:idx + 1200]
        m = re.search(r'"Authorization"\s*:\s*"Bearer\s+([A-Za-z0-9_.\-]+)"', block)
        if m:
            return m.group(1)
        m = re.search(r"Bearer\s+([A-Za-z0-9_.\-]+)", block)
        if m:
            return m.group(1)
    raise RuntimeError("Adaption credential not found in OpenCode config")


def fetch(dataset_id: str, output: pathlib.Path, file_format: str = "jsonl") -> int:
    key = load_adaption_key()
    url = BASE.format(dataset_id)
    r = requests.get(
        url,
        params={"fileFormat": file_format},
        headers={"Authorization": f"Bearer {key}"},
        timeout=300,
    )
    r.raise_for_status()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(r.content)
    rows = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    print(f"saved {output} ({len(rows)} rows, {len(r.content)} bytes)")
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    fetch(sys.argv[1], pathlib.Path(sys.argv[2]))
