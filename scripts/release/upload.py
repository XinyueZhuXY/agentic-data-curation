"""Upload released checkpoints and demonstrations to Hugging Face.

Reads scripts/release/upload_manifest.json (what goes where) and a local sources file that maps each
item id to the path holding it on the current machine. Items whose source is not present here
are skipped, so the script can be run once on every machine that holds part of the release.

    python scripts/release/upload.py --sources scripts/release/sources.local.json --dry-run
    python scripts/release/upload.py --sources scripts/release/sources.local.json --only mimicgen_coffee_act
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_config(path):
    cfg = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            key, value = line.split(":", 1)
            cfg[key.strip()] = value.strip()
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", required=True, help="JSON: item id -> {path} or {dir}, optional {rename: {old: new}}")
    p.add_argument("--manifest", default=ROOT / "scripts" / "release" / "upload_manifest.json")
    p.add_argument("--only", nargs="*", default=[], help="setting ids to upload (default: all)")
    p.add_argument("--with-images", action="store_true", help="also upload the large image files")
    p.add_argument("--public", action="store_true", help="create the repositories as public")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = read_config(ROOT / "scripts" / "release" / "config.yaml")
    if cfg["hf_org"] == "HF_ORG":
        raise SystemExit("set hf_org in scripts/release/config.yaml first")
    repos = {
        "model": (f"{cfg['hf_org']}/{cfg['hf_model_repo']}", "model"),
        "dataset": (f"{cfg['hf_org']}/{cfg['hf_dataset_repo']}", "dataset"),
    }
    items = json.loads(Path(args.manifest).read_text())["items"]
    sources = json.loads(Path(args.sources).read_text())

    api = None
    if not args.dry_run:
        from huggingface_hub import HfApi
        api = HfApi()
        for repo_id, repo_type in repos.values():
            api.create_repo(repo_id, repo_type=repo_type, private=not args.public, exist_ok=True)

    total = 0
    for item in items:
        setting = item["id"].split("/", 1)[0]
        if args.only and setting not in args.only:
            continue
        if item["optional"] and not args.with_images:
            continue
        src = sources.get(item["id"], {})
        repo_id, repo_type = repos[item["repo"]]
        if item["repo"] == "model":
            base = src.get("dir", "")
            paths = [os.path.join(base, f) for f in item["files"]]
        else:
            paths = [src.get("path", "")]
        if not all(os.path.exists(x) for x in paths):
            print(f"skip    {item['id']} (not on this machine)")
            continue
        total += item["bytes"]
        print(f"upload  {item['id']} -> {repo_id}/{item['path_in_repo']} ({item['bytes'] / 1e9:.2f} GB)")
        if args.dry_run:
            continue
        for path in paths:
            if item["repo"] == "model":
                target = f"{item['path_in_repo']}/{os.path.basename(path)}"
            else:
                target = item["path_in_repo"]
            if os.path.isdir(path):
                rename = src.get("rename", {})
                api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=path, path_in_repo=target,
                                  ignore_patterns=list(rename))
                for old, new in rename.items():
                    if os.path.exists(os.path.join(path, old)):
                        api.upload_file(repo_id=repo_id, repo_type=repo_type, path_or_fileobj=os.path.join(path, old),
                                        path_in_repo=f"{target}/{new}")
            else:
                api.upload_file(repo_id=repo_id, repo_type=repo_type, path_or_fileobj=path, path_in_repo=target)
    print(f"total   {total / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
