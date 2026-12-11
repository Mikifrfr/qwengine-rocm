#!/usr/bin/env python3
"""Download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB for qwengine-rocm (Windows, stdlib only).

The checkpoint is 13 safetensors shards. This tool downloads the four that carry the text model
plus the index/config/tokenizer files, and carves the single 32 KB shard-9 tensor
(`layers.0.attn_hyper_connection.hc_norm.weight`) into a legal one-tensor
`layer0_hc_norm.safetensors` sidecar with HTTP Range requests. The 11.5 GiB PLE n-gram engram is
*not* downloaded: qwengine-rocm reuses the existing IQ4_NL engram from
`UD-IQ2_XXS-00002-of-00002.gguf` via io::PleStore.

Examples
--------
    # Show what would be downloaded (no writes, a few HEAD requests)
    python tools/download_mia_exl3_16gb.py --dry-run

    # Fetch only the 32 KB sidecar (useful to verify Range support)
    python tools/download_mia_exl3_16gb.py --sidecar-only

    # Everything (resumable; rerun after an interruption)
    python tools/download_mia_exl3_16gb.py

No third-party packages are used: urllib + json + struct are enough.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB"
DEFAULT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "qwen4_exl3_16gb",
)

SMALL_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
]
SHARD_FILES = [f"model-{i:05d}-of-00013.safetensors" for i in range(10, 14)]
SIDECAR_SHARD = "model-00009-of-00013.safetensors"
SIDECAR_NAME = "layer0_hc_norm.safetensors"
SIDECAR_TENSOR = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"

CHUNK = 1 << 20  # 1 MiB
USER_AGENT = "qwengine-rocm-exl3-downloader/1.0 (+stdlib urllib)"


class DownloadError(RuntimeError):
    pass


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TiB"


def url_for(repo: str, filename: str) -> str:
    # HF's resolve endpoint redirects to the CDN; urllib follows redirects for GET and HEAD.
    return f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(filename)}"


def request(url: str, method: str = "GET", headers: dict | None = None, timeout: float = 60.0):
    h = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, method=method, headers=h)
    return urllib.request.urlopen(req, timeout=timeout)


def remote_size(url: str, timeout: float) -> int | None:
    """Content-Length of the final object, or None when the server will not say."""
    try:
        with request(url, method="HEAD", timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except urllib.error.HTTPError as exc:
        if exc.code not in (403, 405, 501):
            raise
    # Some CDNs reject HEAD; ask for a single byte and read Content-Range.
    try:
        with request(url, headers={"Range": "bytes=0-0"}, timeout=timeout) as resp:
            content_range = resp.headers.get("Content-Range", "")
            resp.read(1)
            if "/" in content_range:
                tail = content_range.rsplit("/", 1)[1].strip()
                if tail.isdigit():
                    return int(tail)
            length = resp.headers.get("Content-Length")
            return int(length) if length is not None else None
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            return None
        raise


def fetch_range(url: str, start: int, end: int, timeout: float) -> bytes:
    """Inclusive byte range [start, end]."""
    if end < start:
        return b""
    with request(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout) as resp:
        data = resp.read()
        if resp.status == 206:
            return data
        if resp.status == 200:
            # Server ignored Range; the body is the whole file.
            return data[start:end + 1]
        raise DownloadError(f"unexpected HTTP {resp.status} for range {start}-{end}")


def download_file(url: str, dest: str, timeout: float, dry_run: bool) -> None:
    name = os.path.basename(dest)
    size = remote_size(url, timeout)
    local = os.path.getsize(dest) if os.path.exists(dest) else 0

    if size is not None and local == size:
        print(f"  {name}: already complete ({human(size)})")
        return
    if size is not None and local > size:
        print(f"  {name}: local file is larger than remote; restarting")
        local = 0
        if not dry_run:
            os.remove(dest)

    if dry_run:
        suffix = f" (resume at {human(local)})" if local else ""
        print(f"  {name}: {human(size) if size is not None else 'unknown size'}{suffix}")
        return

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    mode = "ab" if local else "wb"
    headers = {"Range": f"bytes={local}-"} if local else {}
    try:
        resp = request(url, headers=headers, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and size is not None and local >= size:
            print(f"  {name}: already complete")
            return
        raise
    with resp:
        if local and resp.status != 206:
            # Range was ignored: restart from zero to avoid duplicating the prefix.
            print(f"  {name}: server ignored Range, restarting")
            mode = "wb"
            local = 0
        total = size if size is not None else None
        if total is None:
            content_range = resp.headers.get("Content-Range", "")
            if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                total = int(content_range.rsplit("/", 1)[1])

        done = local
        started = time.monotonic()
        last = 0.0
        with open(dest, mode) as out:
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last > 0.25 or (total is not None and done >= total):
                    last = now
                    speed = (done - local) / max(now - started, 1e-9)
                    if total:
                        pct = 100.0 * done / total
                        eta = (total - done) / speed if speed > 1 else 0.0
                        line = (f"  {name}: {pct:5.1f}%  {human(done)}/{human(total)}  "
                                f"{human(speed)}/s  ETA {int(eta // 60):02d}:{int(eta % 60):02d}")
                    else:
                        line = f"  {name}: {human(done)}  {human(speed)}/s"
                    sys.stdout.write("\r" + line + "   ")
                    sys.stdout.flush()
    sys.stdout.write("\r" + " " * 110 + "\r")
    sys.stdout.flush()
    final = os.path.getsize(dest)
    print(f"  {name}: done ({human(final)})")
    if total is not None and final != total:
        raise DownloadError(f"{name}: downloaded {final} bytes, expected {total}")


def read_safetensors_header(url: str, timeout: float) -> tuple[int, dict]:
    head = fetch_range(url, 0, 7, timeout)
    if len(head) != 8:
        raise DownloadError("shard header: short read")
    header_len = struct.unpack("<Q", head)[0]
    if header_len == 0 or header_len > (512 << 20):
        raise DownloadError(f"shard header length {header_len} is implausible")
    raw = fetch_range(url, 8, 8 + header_len - 1, timeout)
    if len(raw) != header_len:
        raise DownloadError("shard header: short JSON read")
    try:
        table = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - report the server payload problem verbatim
        raise DownloadError(f"shard header is not valid JSON: {exc}") from exc
    if not isinstance(table, dict):
        raise DownloadError("shard header is not a JSON object")
    return 8 + header_len, table


def extract_sidecar(dest_dir: str, repo: str, timeout: float, force: bool, dry_run: bool) -> None:
    dest = os.path.join(dest_dir, SIDECAR_NAME)
    url = url_for(repo, SIDECAR_SHARD)
    print(f"Sidecar: {SIDECAR_NAME} <- {SIDECAR_SHARD} (Range)")

    data_offset, table = read_safetensors_header(url, timeout)
    if SIDECAR_TENSOR not in table:
        raise DownloadError(f"{SIDECAR_TENSOR} is not in {SIDECAR_SHARD}")
    info = table[SIDECAR_TENSOR]
    dtype = info.get("dtype")
    shape = info.get("shape")
    begin, end = info.get("data_offsets", [0, 0])
    if dtype != "BF16" or shape != [8192]:
        raise DownloadError(f"unexpected sidecar tensor: dtype={dtype} shape={shape}")
    payload_bytes = end - begin
    print(f"  tensor: {dtype} {shape}  {payload_bytes} B at data+{begin}..{end}")

    header = {
        SIDECAR_TENSOR: {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [0, payload_bytes],
        }
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    target_bytes = 8 + len(raw) + payload_bytes

    if dry_run:
        print(f"  would write {dest} ({target_bytes} B)")
        return

    if os.path.exists(dest) and not force:
        try:
            with open(dest, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                existing = json.loads(fh.read(hlen).decode("utf-8"))
            ok = (existing.get(SIDECAR_TENSOR, {}).get("shape") == [8192] and
                  os.path.getsize(dest) >= 8 + hlen + payload_bytes)
            if ok:
                print(f"  {SIDECAR_NAME} already present; keeping it (use --force to refresh)")
                return
        except Exception:  # noqa: BLE001 - rebuild a corrupt/foreign sidecar
            pass

    payload = fetch_range(url, data_offset + begin, data_offset + end - 1, timeout)
    if len(payload) != payload_bytes:
        raise DownloadError(f"sidecar payload short read: {len(payload)} != {payload_bytes}")

    os.makedirs(dest_dir, exist_ok=True)
    tmp = dest + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(payload)
    os.replace(tmp, dest)

    # Re-open what we wrote and validate the same way the C++ reader will.
    with open(dest, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        check = json.loads(fh.read(hlen).decode("utf-8"))
    entry = check[SIDECAR_TENSOR]
    assert entry["dtype"] == "BF16" and entry["shape"] == [8192]
    assert entry["data_offsets"] == [0, payload_bytes]
    assert os.path.getsize(dest) == 8 + hlen + payload_bytes
    print(f"  wrote {dest} ({os.path.getsize(dest)} B) and validated it")


def verify_dir(dest_dir: str) -> None:
    print("Local files:")
    total = 0
    for name in SMALL_FILES + SHARD_FILES + [SIDECAR_NAME]:
        path = os.path.join(dest_dir, name)
        if not os.path.exists(path):
            print(f"  MISSING  {name}")
            continue
        size = os.path.getsize(path)
        total += size
        print(f"  {size:>15,}  {name}")
    print(f"  {total:>15,}  total ({human(total)})")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Download the EXL3-16GB Qwen4 checkpoint for qwengine-rocm (stdlib only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help="destination directory")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo id")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, download nothing")
    parser.add_argument("--sidecar-only", action="store_true",
                        help="only fetch/extract layer0_hc_norm.safetensors")
    parser.add_argument("--no-shards", action="store_true",
                        help="download the small files + sidecar, but not shards 10..13")
    parser.add_argument("--force", action="store_true", help="re-extract the sidecar even if valid")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    parser.add_argument("--verify-only", action="store_true", help="only list local files")
    args = parser.parse_args(argv)

    print(f"repo: {args.repo}")
    print(f"dir : {os.path.abspath(args.dir)}")
    if args.verify_only:
        verify_dir(args.dir)
        return 0

    try:
        if not args.sidecar_only:
            if not args.no_shards:
                print(f"Shards: {len(SHARD_FILES)} x ~3.8-4.5 GiB")
            print("Files:")
            for name in SMALL_FILES:
                download_file(url_for(args.repo, name), os.path.join(args.dir, name),
                              args.timeout, args.dry_run)
            if not args.no_shards:
                for name in SHARD_FILES:
                    download_file(url_for(args.repo, name), os.path.join(args.dir, name),
                                  args.timeout, args.dry_run)

        extract_sidecar(args.dir, args.repo, args.timeout, args.force, args.dry_run)
        if args.dry_run:
            print("Dry run complete: nothing was written.")
        else:
            verify_dir(args.dir)
        return 0
    except (DownloadError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        print("Partial files are kept; rerun the same command to resume.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
