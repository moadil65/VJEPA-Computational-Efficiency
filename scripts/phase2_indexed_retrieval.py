#!/usr/bin/env python3
"""Index original SSv2 IDs from pinned Parquet path columns, then plan asset reads.

The network operations are explicit curl configurations. Video bytes are fetched
only for the frozen IDs. Archive-overlap equality is required before promotion.
"""
import argparse
import io
import json
from pathlib import Path
import shutil
from urllib.parse import quote

from phase2_prepare import ROOT, digest, read, save

WORK = ROOT / "phase2/retrieval"


class TailView(io.RawIOBase):
    def __init__(self, tail, size):
        self.tail, self.size, self.position = tail, size, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if self.position < 0:
            raise ValueError("Negative position")
        return self.position

    def read(self, n=-1):
        start = self.position
        end = self.size if n < 0 else min(self.size, start + n)
        data = bytearray(max(0, end - start))
        for offset, source in ((0, b"PAR1"), (self.size - len(self.tail), self.tail)):
            left, right = max(start, offset), min(end, offset + len(source))
            if left < right:
                data[left-start:right-start] = source[left-offset:right-offset]
        self.position = end
        return bytes(data)


def curl_plan(path, requests):
    blocks = []
    for url, output in requests:
        output.parent.mkdir(parents=True, exist_ok=True)
        # JSON quoting is the same string escaping used by curl config double quotes.
        blocks.append("\n".join([
            f"url = {json.dumps(url)}", f"output = {json.dumps(str(output))}",
            "location", "fail", "retry = 3", "retry-all-errors", "connect-timeout = 20", "max-time = 120",
        ]))
    Path(path).write_text("\nnext\n".join(blocks) + "\n")


def index():
    import pyarrow.parquet as pq
    shards, info = read(WORK / "shards.json"), read(WORK / "info.json")
    wanted = {r["video_id"] for r in read(ROOT / "phase2/subset.json")["videos"]}
    matches, seen, offset = [], set(), 0
    for item in sorted(shards, key=lambda row: row["path"]):
        tail_path = WORK / "tails" / (Path(item["path"]).name + ".tail")
        tail = tail_path.read_bytes()
        if len(tail) != 16384:
            raise ValueError(f"Unexpected HTTP range response size: {tail_path}")
        parquet = pq.ParquetFile(TailView(tail, item["size"]))
        # Enforce that only the fully downloaded path column is consulted.
        for group in range(parquet.num_row_groups):
            column = next(parquet.metadata.row_group(group).column(i)
                          for i in range(parquet.metadata.num_columns)
                          if parquet.metadata.row_group(group).column(i).path_in_schema == "video.path")
            beginning = column.dictionary_page_offset if column.dictionary_page_offset is not None else column.data_page_offset
            if beginning < item["size"] - len(tail):
                raise ValueError("Path column extends beyond downloaded tail")
        rows = parquet.read(columns=["video.path"]).to_pydict()["video"]
        for local, row in enumerate(rows):
            video_id = Path(row["path"]).stem
            if video_id in seen:
                raise ValueError(f"Duplicate indexed video ID: {video_id}")
            seen.add(video_id)
            if video_id in wanted:
                matches.append({"video_id": video_id, "original_path": row["path"],
                                "row_index": offset + local, "shard": item["path"],
                                "tail_sha256": digest(tail_path)})
        offset += len(rows)
    if {row["video_id"] for row in matches} != wanted:
        raise ValueError("Indexed mirror does not contain every frozen video ID")
    save(WORK / "index.json", {"repository": "jxie/something_something_v2", "revision": info["sha"],
                               "indexed_videos": offset, "matches": matches})
    requests = []
    for row in matches:
        url = f"https://datasets-server.huggingface.co/rows?dataset=jxie%2Fsomething_something_v2&config=default&split=train&offset={row['row_index']}&length=1"
        requests.append((url, WORK / "metadata" / f"{row['video_id']}.json"))
    curl_plan(WORK / "metadata.curl", requests)
    print(f"Indexed {offset} original IDs; matched {len(matches)} frozen IDs", flush=True)


def videos():
    index = read(WORK / "index.json")
    requests = []
    for row in index["matches"]:
        data = read(WORK / "metadata" / f"{row['video_id']}.json")
        asset = data["rows"][0]
        if asset["row_idx"] != row["row_index"]:
            raise ValueError("Asset API returned an unexpected row")
        url = asset["row"]["video"]["src"]
        expected = f"/jxie/something_something_v2/--/{index['revision']}/--/default/train/{row['row_index']}/video/"
        if expected not in url:
            raise ValueError("Asset does not match the indexed source revision and row")
        requests.append((url, WORK / "copies" / f"{row['video_id']}.webm"))
    curl_plan(WORK / "videos.curl", requests)
    print(f"Prepared {len(requests)} video requests", flush=True)


def finalize():
    index = read(WORK / "index.json")
    checks = []
    for row in index["matches"]:
        source = WORK / "copies" / f"{row['video_id']}.webm"
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError(f"Missing asset: {source}")
        target = ROOT / "data/ssv2/videos" / source.name
        sha = digest(source)
        comparison = digest(target) == sha if target.exists() else None
        if comparison is False:
            raise ValueError(f"Indexed asset differs from verified archive copy: {row['video_id']}")
        checks.append(dict(row, video_sha256=sha, bytes=source.stat().st_size,
                           matches_verified_archive_copy=comparison))
    overlap = sum(row["matches_verified_archive_copy"] is True for row in checks)
    if overlap < 1:
        raise ValueError("At least one verified archive overlap is required before accepting this retrieval route")
    for row in checks:
        source = WORK / "copies" / f"{row['video_id']}.webm"
        target = ROOT / "data/ssv2/videos" / source.name
        if not target.exists():
            tmp = target.with_suffix(".webm.tmp")
            shutil.copyfile(source, tmp)
            tmp.replace(target)
    save(WORK / "video_integrity.json", {"revision": index["revision"], "videos": checks,
                                         "archive_overlap_exact_matches": overlap})
    print(f"Prepared all {len(checks)} frozen videos; {overlap} archive overlaps match byte-for-byte", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index", "videos", "finalize"])
    args = parser.parse_args()
    {"index": index, "videos": videos, "finalize": finalize}[args.command]()
