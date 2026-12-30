# SPDX-License-Identifier: Apache-2.0
"""Resolve one published vLLM Daily image for the entire CI run."""

import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile


def image_ref(data, registry, version):
    # Never extract files from an artifact into the runner's workspace.
    with ZipFile(io.BytesIO(data)) as archive:
        names = sorted(archive.namelist())
        if names not in (["tag.txt"], ["digest.txt", "tag.txt"]) or any(
            member.file_size > 512 for member in archive.infolist()
        ):
            raise ValueError("unexpected Daily image metadata")
        tag = archive.read("tag.txt").decode("ascii").strip()
        if not re.fullmatch(re.escape(registry) + r"/[a-z0-9._/-]+/vllm:[\w.-]+-\d{8}-\d{4}", tag):
            raise ValueError("unexpected Daily registry or image tag")
        if f"/vllm:{version}-" not in tag:
            return None
        # Older publishers only recorded the timestamped tag.
        if "digest.txt" in names:
            digest = archive.read("digest.txt").decode("ascii").strip()
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
                raise ValueError("invalid Daily image digest")
            tag += "@" + digest
        return tag


def resolve(get, branch, registry, version):
    if not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", registry):
        raise ValueError("invalid HARBOR_SITE")
    entries = json.loads(get("artifacts?name=image-tag-vllm&per_page=100"))["artifacts"]
    for entry in sorted(entries, key=lambda item: item["created_at"], reverse=True):
        run = entry.get("workflow_run") or {}
        if (entry["expired"] or entry["name"] != "image-tag-vllm" or run.get("head_branch") != branch
                or not run.get("repository_id") or run.get("head_repository_id") != run["repository_id"]):
            continue
        run_id = int(run["id"])
        build = json.loads(get(f"runs/{run_id}"))
        if (build["path"] != ".github/workflows/nightly-image.yml"
                or build["event"] not in ("workflow_dispatch", "schedule")
                or build["head_branch"] != branch or build["head_sha"] != run["head_sha"]
                or build["status"] != "completed" or build["conclusion"] != "success"):
            continue
        if not 0 < entry["size_in_bytes"] <= 16384:
            raise ValueError("unexpected Daily artifact size")
        ref = image_ref(get(f"artifacts/{int(entry['id'])}/zip"), registry, version)
        if ref:
            return run_id, ref
    raise ValueError(f"no published vLLM {version} image on {branch}; run Nightly Image first")


def main():
    def get(path):
        return subprocess.check_output(["gh", "api", f"repos/{repo}/actions/{path}"], timeout=30)

    repo = os.environ["GITHUB_REPOSITORY"]
    card = json.loads(Path(__file__).with_name("line_card.json").read_text())
    version = card["targets"]["vllm"]["version"]
    branch = os.environ["DAILY_BRANCH"]
    run, image = resolve(get, branch, os.environ["HARBOR_SITE"], version)
    print(f"vLLM Daily from {branch}, run {run}, image {image}", file=sys.stderr)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(f"vLLM Daily [{run}]({os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/{run}) `{image}`", file=summary)
    print(image)


if __name__ == "__main__":
    main()
