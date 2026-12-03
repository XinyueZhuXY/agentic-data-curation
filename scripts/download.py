"""Download released checkpoints and demonstrations of one setting from Hugging Face
(xinyue-zhu/agentic-data-curation and xinyue-zhu/agentic-data-curation-demos, named in scripts/release/config.yaml).

    python scripts/download.py --setting mimicgen_coffee_act --what checkpoints --out downloads
    python scripts/download.py --setting mimicgen_coffee_act --what demos --column final_code --out downloads

Files land in OUT/<setting>/<column>/..., the layout of scripts/release/upload_manifest.json.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_config():
    cfg = {}
    for line in (ROOT / "scripts" / "release" / "config.yaml").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            key, value = line.split(":", 1)
            cfg[key.strip()] = value.strip()
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True)
    p.add_argument("--what", choices=["checkpoints", "demos"], default="checkpoints")
    p.add_argument("--column", choices=["benchmark_data", "initial_code", "final_code"], default=None)
    p.add_argument("--with-images", action="store_true", help="also fetch the large image files")
    p.add_argument("--out", default="downloads")
    a = p.parse_args()

    from huggingface_hub import snapshot_download

    cfg = read_config()
    repo_type = "model" if a.what == "checkpoints" else "dataset"
    repo_id = f"{cfg['hf_org']}/{cfg['hf_model_repo' if repo_type == 'model' else 'hf_dataset_repo']}"
    items = json.loads((ROOT / "scripts" / "release" / "upload_manifest.json").read_text())["items"]
    patterns = []
    for item in items:
        if item["repo"] != repo_type or not item["id"].startswith(a.setting + "/"):
            continue
        if a.column and item["path_in_repo"].split("/")[1] != a.column:
            continue
        if item["optional"] and not a.with_images:
            continue
        if item.get("uploaded") is False:   # listed for reference; regenerate with scripts/collect.py
            print(f"not hosted: {item['path_in_repo']} (collect it with scripts/collect.py)")
            continue
        patterns += [item["path_in_repo"], item["path_in_repo"] + "/*"]
    if not patterns:
        raise SystemExit(f"nothing released for {a.setting} ({a.what})")
    path = snapshot_download(repo_id, repo_type=repo_type, allow_patterns=patterns, local_dir=a.out)
    print(path)


if __name__ == "__main__":
    main()
