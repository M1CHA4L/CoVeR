"""Fetch two exact instruction strata from the public human-verified RoboRewardBench split."""

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

REPO = "teetone/RoboReward"
BASE = "https://huggingface.co"
TASKS = {
    "austin_sirius_dataset_converted_externally_to_rlds": "insert the blue gear onto the right peg, followed by the red gear.",
    "berkeley_autolab_ur5": "put the ranch bottle into the pot",
}


def read_url(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    info = json.loads(read_url(f"{BASE}/api/datasets/{REPO}/revision/{quote(args.revision, safe='')}"))
    revision = info["sha"]
    prefix = f"{BASE}/datasets/{REPO}/resolve/{revision}/test/"
    metadata = [json.loads(line) for line in read_url(prefix + "metadata.jsonl").splitlines()]
    subset = []
    for row in metadata:
        source = row["file_name"].split("/")[0]
        if TASKS.get(source) != row["task"].strip().lower():
            continue
        subset.append({"source": source, **{key: row[key] for key in ("file_name", "task", "reward")}})
    if not subset or set(row["source"] for row in subset) != set(TASKS):
        raise RuntimeError("Both pilot task strata are required")
    manifest = {"repo": REPO, "revision": revision, "test_split_count": len(metadata), "rows": subset}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Use a separate output directory for a different dataset revision or subset")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    def download(row):
        key = row["file_name"]
        path = args.output / "videos" / key
        if path.is_file() and path.stat().st_size:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(prefix + quote(key, safe="/"), timeout=18) as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out)
                break
            except (TimeoutError, URLError) as exc:
                permanent = isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429
                if permanent or attempt == 2:
                    raise
                time.sleep(1 + attempt)
        if not part.stat().st_size:
            raise RuntimeError(f"Empty video: {key}")
        part.replace(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(download, subset), start=1):
            if n % 20 == 0 or n == len(subset):
                print(f"Downloaded {n}/{len(subset)}", flush=True)
    print(Counter((r["source"], r["reward"]) for r in subset))


if __name__ == "__main__":
    main()
