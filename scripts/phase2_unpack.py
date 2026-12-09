#!/usr/bin/env python3
"""Verify pinned archive parts and stream out only the 360 selected videos."""
import hashlib
import argparse
import io
import json
from pathlib import Path
import shutil
import tarfile

from phase2_prepare import ROOT, digest, read, save


class JoinedParts(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def read(self, size=-1):
        chunks = []
        while size != 0:
            if self.current is None:
                try:
                    self.current = next(self.paths).open("rb")
                except StopIteration:
                    break
            chunk = self.current.read(size)
            if not chunk:
                self.current.close()
                self.current = None
                continue
            chunks.append(chunk)
            if size > 0:
                size -= len(chunk)
        return b"".join(chunks)

    def close(self):
        if self.current:
            self.current.close()
        super().close()


def main(partial=False):
    provenance = read(ROOT / "phase2/source_provenance.json")
    records = []
    paths = []
    for part in provenance["parts"]:
        path = ROOT / "data/ssv2/downloads" / Path(part["path"]).name
        if not path.is_file() or path.stat().st_size != part["size"]:
            if partial:
                break
            raise ValueError(f"Missing or incomplete archive part: {path}")
        got = digest(path)
        expected = part["lfs"]["oid"]
        if got != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        records.append({"file": path.name, "bytes": path.stat().st_size, "sha256": got, "valid": True})
        paths.append(path)
        print(f"Verified {path.name}", flush=True)
    if not paths:
        raise ValueError("No complete archive prefix is available yet")
    save(ROOT / ("phase2/archive_integrity_partial.json" if partial else "phase2/archive_integrity.json"), records)
    wanted = {r["video_id"] for r in read(ROOT / "phase2/subset.json")["videos"]}
    found = set()
    output = ROOT / "data/ssv2/videos"
    output.mkdir(parents=True, exist_ok=True)
    try:
        with JoinedParts(paths) as joined, tarfile.open(fileobj=joined, mode="r|gz") as archive:
            for member in archive:
                name = Path(member.name)
                if member.isfile() and name.suffix == ".webm" and name.stem in wanted:
                    if name.stem in found:
                        raise ValueError(f"Duplicate archive video ID: {name.stem}")
                    source = archive.extractfile(member)
                    path = output / f"{name.stem}.webm"
                    tmp = path.with_suffix(".webm.tmp")
                    with source, tmp.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    tmp.replace(path)
                    found.add(name.stem)
                    if len(found) % 30 == 0:
                        print(f"Extracted {len(found)}/{len(wanted)} selected videos", flush=True)
    except (EOFError, tarfile.ReadError):
        if not partial:
            raise
    save(ROOT / ("phase2/unpack_status_partial.json" if partial else "phase2/unpack_status.json"),
         {"selected": len(wanted), "extracted": len(found), "partial": partial,
          "missing_ids": sorted(wanted - found)})
    print(f"Extracted {len(found)} selected videos; partial={partial}", flush=True)
    if not partial and found != wanted:
        raise ValueError(f"Missing selected IDs: {sorted(wanted - found)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-prefix", action="store_true", help="Only for smoke-test preparation while downloading; never marks the complete dataset ready")
    main(parser.parse_args().available_prefix)
