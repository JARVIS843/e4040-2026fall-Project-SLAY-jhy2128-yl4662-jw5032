"""Download and verify the ImageNet ILSVRC2012 training and validation archives."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from itertools import zip_longest
from pathlib import Path
import shutil
import subprocess
import time


PRIMARY = (
    "https://huggingface.co/datasets/presencesw/ILSVRC2012/resolve/"
    "2afe4287506139972bd229e0d87446b7223aa0c2/"
)
MIRROR = (
    "https://huggingface.co/datasets/HeyEffCV/ILSVRC2012/resolve/"
    "ef12fdbfdf9cef006c08d47e3efa8a1dcdb6a385/"
)
INTERNET_ARCHIVE = (
    "https://archive.org/download/ILSVRC2012_img_train.tar/ILSVRC2012_img_train.tar"
)
TRAIN_LENGTH = 147897477120
CHUNK_SIZE = 64 * 1024 * 1024
LEGACY_CHUNK_SIZE = 256 * 1024 * 1024
BUFFER_SIZE = 8 * 1024 * 1024


@dataclass(frozen=True)
class Part:
    name: str
    length: int
    sha256: str
    archive_offset: int | None = None


TRAIN_PARTS = (
    Part("ILSVRC2012_img_train.tar.001", 41943040000, "aa2ac6c08c01ff312f4a1dc58e61e1591e4604cdc1f2f40d84715d15c863ebeb", 0),
    Part("ILSVRC2012_img_train.tar.002", 41943040000, "42cd63901b9dd676d0e449f160a192c7f3aec0d2e34b7202f80bfab86018c7be", 41943040000),
    Part("ILSVRC2012_img_train.tar.003", 41943040000, "1350fdba89f83945683fb8556c24f55383fb1c58288cb34e99efb9ef90fb58f9", 83886080000),
    Part("ILSVRC2012_img_train.tar.004", 22068357120, "0df379b9fe167d3fd843639796672bb0cdbcef38220c50dfd183cf1b73c15d39", 125829120000),
)
VALIDATION_PARTS = (
    Part("ILSVRC2012_img_val.tar", 6744924160, "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0"),
)
SPLITS = {
    "train": (TRAIN_PARTS, "1d675b47d978889d74fa0da5fadfb00e"),
    "val": (VALIDATION_PARTS, "29b22e2961454d5413ddabcf34fc5622"),
}


@dataclass(frozen=True)
class Chunk:
    part: Part
    start: int
    end: int
    path: Path


def report(split, message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{split}] {message}", flush=True)


@contextmanager
def exclusive_download(path):
    with path.open("a+b") as handle:
        try:
            if hasattr(__import__("os"), "O_BINARY"):
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another download is using {path.parent / path.stem}") from error
        yield


def plan_chunks(staging, part):
    for block in range(0, part.length, LEGACY_CHUNK_SIZE):
        stop = min(block + LEGACY_CHUNK_SIZE, part.length)
        legacy = staging / f"{part.name}.r{block:012d}"
        if legacy.is_file() and legacy.stat().st_size == stop - block:
            yield Chunk(part, block, stop, legacy)
            continue
        for start in range(block, stop, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, stop)
            path = staging / f"{part.name}.r{start:012d}.{end - start}"
            yield Chunk(part, start, end, path)


def ready(chunk):
    return chunk.path.is_file() and chunk.path.stat().st_size == chunk.end - chunk.start


def signed_redirect(url):
    result = subprocess.run(
        ["curl", "--silent", "--show-error", "--fail", "--head", "--max-time", "10", url],
        capture_output=True, text=True, encoding="latin-1",
    )
    return next(
        (line.partition(": ")[2] for line in result.stdout.splitlines()
         if line.lower().startswith("location: https://")),
        url,
    )


def download_chunk(chunk, redirects, archive_fallback):
    partial = chunk.path.with_suffix(chunk.path.suffix + ".partial")
    transfer = chunk.path.with_suffix(chunk.path.suffix + ".segment")
    headers = chunk.path.with_suffix(chunk.path.suffix + ".headers")
    target_bytes = chunk.end - chunk.start
    if partial.is_file() and partial.stat().st_size > target_bytes:
        partial.unlink()
    sources = redirects[chunk.part]
    for attempt in range(16):
        received = partial.stat().st_size if partial.exists() else 0
        if received == target_bytes:
            partial.replace(chunk.path)
            return target_bytes
        source, offset, total = sources[(attempt + chunk.start // CHUNK_SIZE) % len(sources)]
        if archive_fallback and attempt in (6, 12) and chunk.part.archive_offset is not None:
            source, offset, total = INTERNET_ARCHIVE, chunk.part.archive_offset, TRAIN_LENGTH
        start = chunk.start + received + offset
        stop = chunk.end - 1 + offset
        remaining = target_bytes - received
        transfer.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        result = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location",
             "--connect-timeout", "7", "--max-time", "40",
             "--speed-time", "15", "--speed-limit", "262144",
             "--range", f"{start}-{stop}", "--max-filesize", str(remaining),
             "--dump-header", str(headers), "--write-out", "%{http_code}",
             "--output", str(transfer), source],
            capture_output=True, text=True,
        )
        expected = f"content-range: bytes {start}-{stop}/{total}"
        if (
            result.stdout.strip() == "206"
            and headers.is_file()
            and expected in headers.read_text(encoding="latin-1").lower().splitlines()
            and transfer.is_file()
            and 0 < transfer.stat().st_size <= remaining
        ):
            if received == 0:
                transfer.replace(partial)
            else:
                with partial.open("ab") as output, transfer.open("rb") as stream:
                    shutil.copyfileobj(stream, output, BUFFER_SIZE)
                transfer.unlink()
            if partial.stat().st_size == target_bytes:
                partial.replace(chunk.path)
                headers.unlink(missing_ok=True)
                return target_bytes
        time.sleep(min(0.2 * (attempt + 1), 2))
    raise RuntimeError(f"{chunk.part.name}: exhausted retries for bytes {chunk.start}-{chunk.end - 1}")


def download_all(split, chunk_groups, workers, archive_fallback):
    all_chunks = [
        chunk for group in zip_longest(*chunk_groups)
        for chunk in group if chunk is not None
    ]
    total = sum(chunk.end - chunk.start for chunk in all_chunks)
    existing = sum(chunk.end - chunk.start for chunk in all_chunks if ready(chunk))
    if existing == total:
        report(split, f"Found all {total:,} bytes in completed ranges")
        return
    redirects = {}
    for part in {chunk.part for chunk in all_chunks if not ready(chunk)}:
        original = PRIMARY + part.name
        mirror = MIRROR + part.name
        redirects[part] = (
            (signed_redirect(original), 0, part.length),
            (signed_redirect(mirror), 0, part.length),
            (original, 0, part.length),
            (mirror, 0, part.length),
        )

    report(split, f"Resuming with {existing:,}/{total:,} completed bytes, {workers} workers")
    todo = iter(chunk for chunk in all_chunks if not ready(chunk))
    failures = []
    started = time.monotonic()
    last_log = started
    done_bytes = existing
    with ThreadPoolExecutor(max_workers=workers) as executor:
        active = {}

        def submit():
            chunk = next(todo, None)
            if chunk is not None:
                future = executor.submit(download_chunk, chunk, redirects, archive_fallback)
                active[future] = chunk

        for _ in range(workers):
            submit()
        while active:
            finished, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for future in finished:
                chunk = active.pop(future)
                try:
                    done_bytes += future.result()
                except RuntimeError as error:
                    failures.append(chunk)
                    report(split, str(error))
                submit()
            now = time.monotonic()
            if now - last_log >= 15 or not active:
                rate = (done_bytes - existing) / max(now - started, 0.001)
                eta = f"{(total - done_bytes) / rate / 60:.1f} min" if rate else "pending"
                report(
                    split,
                    f"{done_bytes:,}/{total:,} bytes ({done_bytes/total:.1%}), "
                    f"{rate/1e6:.1f} MB/s average, download ETA {eta}",
                )
                last_log = now
    if failures:
        raise RuntimeError(f"{len(failures)} ranges need another attempt. Rerun to resume.")


def assemble(split, parts, chunk_groups, staging, target, expected):
    pending = staging / (target.name + ".assembling")
    report(split, "Assembling ranges and verifying pinned SHA256 and official MD5")
    combined = hashlib.md5()
    with pending.open("wb", buffering=BUFFER_SIZE) as output:
        for part, chunks in zip(parts, chunk_groups, strict=True):
            part_hash = hashlib.sha256()
            for chunk in chunks:
                with chunk.path.open("rb", buffering=BUFFER_SIZE) as stream:
                    for data in iter(lambda: stream.read(BUFFER_SIZE), b""):
                        output.write(data)
                        part_hash.update(data)
                        combined.update(data)
            digest = part_hash.hexdigest()
            if digest != part.sha256:
                raise RuntimeError(f"{part.name}: SHA256 {digest}, expected {part.sha256}")
            report(split, f"{part.name} SHA256 verified")
    digest = combined.hexdigest()
    if digest != expected:
        raise RuntimeError(f"{target.name}: MD5 {digest}, expected {expected}")
    pending.replace(target)
    for chunks in chunk_groups:
        for chunk in chunks:
            chunk.path.unlink(missing_ok=True)
    report(split, f"Ready {target} ({target.stat().st_size:,} bytes, official MD5 {digest})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/imagenet"))
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--archive-fallback", action="store_true", help="allow the Internet Archive train mirror")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if shutil.which("curl") is None:
        parser.error("curl is required")
    parts, expected = SPLITS[args.split]
    directory = args.data_dir.resolve()
    staging = directory / ".download"
    staging.mkdir(parents=True, exist_ok=True)
    target = directory / f"ILSVRC2012_img_{args.split}.tar"
    with exclusive_download(staging / f"{target.name}.lock"):
        if target.is_file():
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() == expected:
                    report(args.split, f"Already verified {target}")
                    return
            raise RuntimeError(f"Existing archive has the wrong MD5: {target}")
        chunk_groups = [list(plan_chunks(staging, part)) for part in parts]
        download_all(args.split, chunk_groups, args.workers, args.archive_fallback)
        assemble(args.split, parts, chunk_groups, staging, target, expected)


if __name__ == "__main__":
    main()
