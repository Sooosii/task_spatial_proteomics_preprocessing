# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["lamindb==2.12.2", "pyyaml"]
# ///
"""Download the test resources listed in `info.test_resources` of `_viash.yaml`.

Handles the same sources as GitHub Actions: LaminDB artifacts and collections (public instances
are read anonymously) and public S3 folders. Run from the root of the repository:

    uv run scripts/sync_resources.py

Copied from scripts/sync_resources.py in openproblems-bio/task_spatial_denoising. The shared
common/scripts/sync_resources cannot read lamin:// paths yet.
"""

import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
LAMIN = re.compile(r"lamin://(?P<instance>[^/]+/[^/]+)/(?P<registry>artifact|collection)/(?P<uid>\w+)/?")


def copy(src, dest):
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
    shutil.copytree(src, dest) if src.is_dir() else shutil.copy2(src, dest)


def sync_lamin(resource):
    import lamindb as ln

    match = LAMIN.match(resource["path"])
    db = ln.DB(match["instance"])
    dest = REPO_ROOT / resource["dest"]
    if match["registry"] == "artifact":
        copy(db.Artifact.get(match["uid"]).cache(), dest)
        return
    prefix = resource.get("strip_prefix", "")
    for artifact in db.Collection.get(match["uid"]).artifacts.all():
        rel = artifact.key[len(prefix):] if artifact.key.startswith(prefix) else Path(artifact.key).name
        copy(artifact.cache(), dest / rel)


def sync_s3(resource):
    bucket, prefix = resource["path"][len("s3://"):].split("/", 1)
    dest = REPO_ROOT / resource["dest"]
    if shutil.which("aws"):
        subprocess.run(["aws", "s3", "sync", "--no-sign-request", resource["path"], str(dest)], check=True)
        return
    # without the aws cli: list and download over https
    base = f"https://{bucket}.s3.amazonaws.com"
    listing = urllib.request.urlopen(f"{base}/?list-type=2&prefix={urllib.parse.quote(prefix)}").read().decode()
    for key in re.findall(r"<Key>([^<]+)</Key>", listing):
        if key.endswith("/"):
            continue
        out = dest / key[len(prefix):].lstrip("/")
        out.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{base}/{urllib.parse.quote(key)}", out)


def main():
    config = yaml.safe_load((REPO_ROOT / "_viash.yaml").read_text())
    resources = config.get("info", {}).get("test_resources") or []
    if not resources:
        print(">> _viash.yaml lists no test_resources, nothing to sync")
    for resource in resources:
        kind = resource.get("type") or resource["path"].split("://")[0]
        print(f">> {resource['path']} -> {resource['dest']}", flush=True)
        {"lamin": sync_lamin, "s3": sync_s3}[kind](resource)
    print(">> Done", flush=True)


if __name__ == "__main__":
    main()
