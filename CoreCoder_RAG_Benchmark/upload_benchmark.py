from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="创建并上传CoreCoder RAG评测知识库")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    existing_response = requests.get(f"{base_url}/v1/knowledge/bases", timeout=30)
    existing_response.raise_for_status()
    existing = {item["name"]: item["id"] for item in existing_response.json().get("items", [])}
    id_map = {}

    for kb in manifest["knowledge_bases"]:
        if kb["name"] in existing:
            kb_id = existing[kb["name"]]
            print(f"复用知识库 {kb['name']} id={kb_id}")
        else:
            response = requests.post(
                f"{base_url}/v1/knowledge/bases",
                json={"name": kb["name"], "description": kb["description"]},
                timeout=30,
            )
            response.raise_for_status()
            kb_id = response.json()["id"]
            print(f"创建知识库 {kb['name']} id={kb_id}")

        id_map[kb["key"]] = kb_id
        handles = []
        files = []
        try:
            for filename in kb["files"]:
                handle = (ROOT / kb["key"] / filename).open("rb")
                handles.append(handle)
                files.append(("files", (filename, handle, "application/octet-stream")))
            response = requests.post(
                f"{base_url}/v1/knowledge/bases/{kb_id}/documents/upload",
                files=files,
                data={"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap},
                timeout=300,
            )
            response.raise_for_status()
            result = response.json()
            print(f"上传完成 completed={result.get('completed')} skipped={result.get('skipped')} failed={result.get('failed')}")
            if result.get("failed"):
                print(json.dumps(result.get("items", []), ensure_ascii=False, indent=2))
        finally:
            for handle in handles:
                handle.close()

    (ROOT / "knowledge_base_ids.json").write_text(
        json.dumps(id_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("知识库ID映射已写入 knowledge_base_ids.json")


if __name__ == "__main__":
    main()
