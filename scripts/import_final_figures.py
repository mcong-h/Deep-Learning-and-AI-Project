#!/usr/bin/env python3
"""Copy original final figures from the team's frozen ZIP releases, without redraws."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile

FILES = {
    "material_graph.png": ("planning", "paper/material_graph.png"),
    "primary_reliability.png": ("heldout", "heldout/figures/primary_reliability.png"),
    "planning_table.png": ("planning", "planning/planning_table.png"),
    "planning_comparison.png": ("planning", "planning/planning_comparison.png"),
    "safety_efficiency.png": ("planning", "planning/safety_efficiency.png"),
}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def archive_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(planning: Path, heldout: Path, destination: Path) -> list[dict]:
    sources = {"planning": planning, "heldout": heldout}
    archive_hashes = {name: archive_sha256(path) for name, path in sources.items()}
    content = {}
    metadata = []
    for name, (kind, member) in FILES.items():
        archive = sources[kind]
        with ZipFile(archive) as z:
            # Do not allow basename matching, since that could silently select the wrong plot.
            data = z.read(member)
        if not data.startswith(PNG_MAGIC):
            raise ValueError(f"Source {archive.name}:{member} is not a PNG")
        content[name] = data
        metadata.append({
            "filename": name,
            "source_archive": archive.name,
            "archive_member": member,
            "source_archive_sha256": archive_hashes[kind],
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        })
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in content.items():
        target = destination / name
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite modified figure: {target}")
    index = destination / "figure_sources.json"
    manifest = {"source": "original frozen research ZIPs", "figures": metadata}
    encoded = json.dumps(manifest, indent=2) + "\n"
    if index.exists() and index.read_text() != encoded:
        raise FileExistsError(f"Refusing to overwrite existing provenance index: {index}")
    for name, data in content.items():
        (destination / name).write_bytes(data)
    index.write_text(encoded)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planning-zip", required=True, type=Path)
    parser.add_argument("--heldout-zip", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/figures/final"))
    args = parser.parse_args()
    result = extract(args.planning_zip, args.heldout_zip, args.output)
    for item in result:
        print(item["filename"], item["size_bytes"], item["sha256"])


if __name__ == "__main__":
    main()
