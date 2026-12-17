"""Upload a JSONL prompt/completion dataset to Adaption via its MCP endpoint.

Usage:
    python scripts/upload_adaption.py data/LocaleZero-v5-ifmt.jsonl [NAME]

The credential is read from ADAPTION_API_KEY or the local OpenCode config into
memory and never printed or stored.
"""
from __future__ import annotations

import json
import pathlib
import sys

import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fetch_adaption import load_adaption_key  # noqa: E402

MCP_URL = "https://api.prod.adaptionlabs.ai/api/v1/mcp"


class MCPClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.url = MCP_URL
        self.headers = {
            "Authorization": f"Bearer {load_adaption_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self.session_id: str | None = None
        self._id = 0
        self._call("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "localezero-uploader", "version": "1.0"},
        })
        self._notify("notifications/initialized")

    def _headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    @staticmethod
    def _parse(response: requests.Response):
        text = response.text
        if text.startswith("event:"):
            datas = []
            for chunk in text.split("\n\n"):
                for line in chunk.splitlines():
                    if line.startswith("data:"):
                        datas.append(json.loads(line[5:].strip()))
            return datas[-1] if datas else None
        return response.json() if text.strip() else None

    def _notify(self, method: str, params: dict | None = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.session.post(self.url, headers=self._headers(), json=payload, timeout=60)

    def _call(self, method: str, params: dict):
        self._id += 1
        payload = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        response = self.session.post(self.url, headers=self._headers(), json=payload, timeout=120)
        if response.headers.get("mcp-session-id"):
            self.session_id = response.headers["mcp-session-id"]
        response.raise_for_status()
        body = self._parse(response)
        if body is None:
            raise RuntimeError(f"Empty MCP response for {method}")
        if "error" in body:
            raise RuntimeError(f"MCP error for {method}: {body['error']}")
        return body["result"]

    def tool(self, name: str, arguments: dict):
        result = self._call("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content", [])
        texts = [c.get("text", "") for c in content if c.get("type") == "text"]
        text = "\n".join(texts)
        if result.get("isError"):
            raise RuntimeError(f"{name} failed: {text[:1000]}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = pathlib.Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else path.name
    client = MCPClient()
    created = client.tool("create_dataset_upload", {
        "name": name,
        "processing_mode": "raw",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
    })
    dataset_id = created["dataset_id"]
    upload = created["upload"]
    body = path.read_bytes()
    print(f"uploading {len(body)} bytes to dataset {dataset_id}...", flush=True)
    put = requests.put(upload["url"], data=body, headers=upload["headers"], timeout=300)
    if put.status_code not in (200, 201):
        raise RuntimeError(f"S3 upload failed: HTTP {put.status_code}: {put.text[:500]}")
    completed = client.tool("complete_dataset_upload", {"dataset_id": dataset_id})
    print(json.dumps({
        "dataset_id": dataset_id,
        "name": name,
        "rows": sum(1 for line in body.splitlines() if line.strip()),
        "status": completed.get("status") if isinstance(completed, dict) else completed,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
