#!/usr/bin/env python3
"""Set the split position an Engram GGUF shard declares.

A split Hy4 Flash build stores its Engram table (``per_layer_token_embd.weight``)
as its own shard, and the shard records which shard of how many it is. To share
one FP8 Engram shard (for example Xylolabs's shard 2 of 2) with a build that has
a different shard count (for example bartowski's 5-shard Q4_K_L, where Engram is
shard 2 of 5), the split fields must match:

  # A copy (free on Btrfs and XFS via reflink, a full copy elsewhere):
  python3 tools/engram_split.py Hy4-flash-Q4_K_M-00002-of-00002.gguf \\
      Hy4-flash-Q4_K_L-00002-of-00005.gguf --shard 2 --of 5
  # Or the file itself; builds that link it must then match the new numbers:
  python3 tools/engram_split.py TABLE.gguf --in-place --shard 2 --of 5

Only the two 16-bit split fields (``split.no`` and ``split.count``) change.
"""
import argparse
import mmap
from pathlib import Path
import struct
import subprocess

UINT16 = 2
_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_string(data, pos):
    (n,) = struct.unpack_from("<Q", data, pos)
    pos += 8
    return data[pos : pos + n].decode("utf-8"), pos + n


def _skip_value(data, pos, tag):
    if tag in _SCALAR_SIZES:
        return pos + _SCALAR_SIZES[tag]
    if tag == 8:
        _, pos = _read_string(data, pos)
        return pos
    if tag == 9:
        elem_tag, count = struct.unpack_from("<IQ", data, pos)
        pos += 12
        for _ in range(count):
            pos = _skip_value(data, pos, elem_tag)
        return pos
    raise SystemExit(f"unsupported GGUF metadata value type {tag}")


def split_fields(path):
    """Return {key: (value_offset, value)} for split.no and split.count."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[0:4] != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        pos = 4
        pos += 4  # version
        pos += 8  # tensor count
        (n_kv,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        fields = {}
        for _ in range(n_kv):
            key, pos = _read_string(data, pos)
            (tag,) = struct.unpack_from("<I", data, pos)
            pos += 4
            if key in ("split.no", "split.count"):
                if tag != UINT16:
                    raise SystemExit(f"{key} has GGUF type {tag}, expected uint16")
                fields[key] = (pos, struct.unpack_from("<H", data, pos)[0])
            pos = _skip_value(data, pos, tag)
    for key in ("split.no", "split.count"):
        if key not in fields:
            raise SystemExit(f"{path} has no {key}; it is not a split shard")
    return fields


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "output", type=Path, nargs="?", help="the copy to write; omit with --in-place"
    )
    parser.add_argument(
        "--in-place", action="store_true", help="change the source file itself"
    )
    parser.add_argument(
        "--shard", type=int, required=True, help="1-based shard number in the target build"
    )
    parser.add_argument(
        "--of", type=int, required=True, help="total shards in the target build"
    )
    args = parser.parse_args()
    if not 1 <= args.shard <= args.of:
        parser.error("--shard must be between 1 and --of")
    if args.in_place == (args.output is not None):
        parser.error("give either an output path or --in-place")
    if args.output is not None and args.output.exists():
        parser.error(f"{args.output} exists; refusing to overwrite it")
    fields = split_fields(args.source)
    old = (fields["split.no"][1] + 1, fields["split.count"][1])
    target = args.source
    if args.output is not None:
        subprocess.run(
            ["cp", "--reflink=auto", "--", str(args.source), str(args.output)],
            check=True,
        )
        target = args.output
    with target.open("r+b") as f:
        for key, value in (("split.no", args.shard - 1), ("split.count", args.of)):
            f.seek(fields[key][0])
            f.write(struct.pack("<H", value))
    print(f"{target}: shard {old[0]} of {old[1]} -> {args.shard} of {args.of}")


if __name__ == "__main__":
    main()
