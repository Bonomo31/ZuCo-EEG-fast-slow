#!/usr/bin/env python3
"""Download/check ZuCo 2.0 from OSF, using only the Python standard library.

Default: MATLAB files for NR/TSR and shared metadata, in ./ZuCo2.0.
Use --kind all only if you also need the much larger raw/preprocessed data.
Examples:
    python3 download_zuco2.py --dry-run
    python3 download_zuco2.py
    python3 download_zuco2.py --tasks NR --kind matlab
    python3 download_zuco2.py --check-only
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

PROJECT = '2urht'
API_ROOT = f'https://api.osf.io/v2/nodes/{PROJECT}/files/osfstorage/'
TASKS = {'NR': 'task1 - NR', 'TSR': 'task2 - TSR'}
KINDS = {'matlab': 'Matlab files', 'raw': 'Raw data', 'preprocessed': 'Preprocessed'}
CHUNK_SIZE = 1024 * 1024
RETRYABLE = {408, 429, 500, 502, 503, 504}
NETWORK_ERRORS = (URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def log(message: str) -> None:
    print(message, flush=True)


def human_size(size: int) -> str:
    value = float(size)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024
    raise AssertionError('unreachable')


def with_query(url: str, **params) -> str:
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update({key: str(value) for key, value in params.items()})
    return urlunsplit(parts._replace(query=urlencode(query)))


def require_https(url: str) -> str:
    if urlsplit(url).scheme != 'https' or not urlsplit(url).netloc:
        raise ValueError(f'Expected an absolute HTTPS URL: {url!r}')
    return url


@dataclass(frozen=True)
class RemoteFile:
    path: str
    file_id: str
    size: int
    url: str
    algorithm: str | None
    digest: str | None
    version: int | None
    modified: str | None

    @classmethod
    def from_osf(cls, item: dict, path: PurePosixPath) -> 'RemoteFile':
        attrs = item['attributes']
        size = attrs.get('size')
        if not isinstance(size, int) or size < 0:
            raise ValueError(f'Missing/invalid remote size for {path}')
        hashes = (attrs.get('extra') or {}).get('hashes') or {}
        algorithm = digest = None
        for name, length in (('sha256', 64), ('md5', 32)):
            if hashes.get(name):
                value = str(hashes[name]).lower()
                if not re.fullmatch(f'[0-9a-f]{{{length}}}', value):
                    raise ValueError(f'Invalid {name} checksum for {path}')
                algorithm, digest = name, value
                break
        version = attrs.get('current_version')
        url = require_https(item['links']['download'])
        if version is not None:
            url = with_query(url, version=version)
        return cls(str(path), str(item['id']), size, url, algorithm, digest, version, attrs.get('date_modified'))


class OSFClient:
    def __init__(self, timeout=60.0, retries=4):
        self.timeout = timeout
        self.retries = retries

    def open(self, url: str, headers: dict | None = None):
        require_https(url)
        request = Request(url, headers={
            'User-Agent': 'ZuCoDownloader/1.0 (public OSF dataset 2urht)',
            'Accept-Encoding': 'identity',
            **(headers or {}),
        })
        return urlopen(request, timeout=self.timeout)

    def pause(self, attempt: int, exc: Exception) -> None:
        delay = min(2 ** attempt, 30)
        if isinstance(exc, HTTPError):
            retry_after = exc.headers.get('Retry-After', '')
            if retry_after.isdigit():
                delay = min(max(delay, int(retry_after)), 60)
        log(f'  Retry in {delay}s: {exc}')
        time.sleep(delay)

    def get_json(self, url: str) -> dict:
        for attempt in range(self.retries + 1):
            try:
                with self.open(url, {'Accept': 'application/vnd.api+json'}) as response:
                    result = json.load(response)
                if not isinstance(result, dict):
                    raise ValueError(f'Invalid OSF JSON document from {url}')
                return result
            except HTTPError as exc:
                if exc.code not in RETRYABLE or attempt == self.retries:
                    raise
                self.pause(attempt, exc)
            except NETWORK_ERRORS as exc:
                if attempt == self.retries:
                    raise
                self.pause(attempt, exc)
        raise AssertionError('unreachable')

    def entries(self, url: str) -> Iterator[dict]:
        url = with_query(url, **{'page[size]': 100})
        visited = set()
        while url:
            if url in visited:
                raise ValueError('OSF pagination cycle detected')
            visited.add(url)
            page = self.get_json(url)
            if not isinstance(page.get('data'), list):
                raise ValueError(f'OSF returned no file list for {url}')
            yield from page['data']
            url = (page.get('links') or {}).get('next')


def safe_parts(path: str) -> tuple[str, ...]:
    if not path or path.startswith('/') or '\\' in path or '\x00' in path:
        raise ValueError(f'Invalid relative path: {path!r}')
    parts = path.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError(f'Invalid relative path: {path!r}')
    return tuple(parts)


def selected(path: PurePosixPath, tasks: set[str], kind: str, only: list[PurePosixPath]) -> bool:
    parts = path.parts
    if parts[0] in TASKS.values() and parts[0] not in tasks:
        return False
    if kind != 'all' and parts[0] in TASKS.values() and len(parts) > 1:
        if parts[1] in KINDS.values() and parts[1] != KINDS[kind]:
            return False
    if only:
        return any(path == prefix or prefix in path.parents or path in prefix.parents for prefix in only)
    return True


def build_plan(client: OSFClient, tasks: set[str], kind='all', only=None) -> list[RemoteFile]:
    only = [PurePosixPath(*safe_parts(value)) for value in (only or [])]
    files = []
    seen_urls = set()
    seen_paths = set()

    def walk(url, parent):
        if url in seen_urls:
            raise ValueError(f'OSF folder cycle or duplicate link at {parent}')
        seen_urls.add(url)
        log(f'Listing /{parent if str(parent) != "." else ""}')
        for item in client.entries(url):
            attrs = item['attributes']
            name = attrs['name']
            if len(safe_parts(name)) != 1:
                raise ValueError(f'Invalid OSF entry name: {name!r}')
            path = parent / name
            if not selected(path, tasks, kind, only):
                continue
            if attrs['kind'] == 'folder':
                related = item['relationships']['files']['links']['related']
                child_url = related['href'] if isinstance(related, dict) else related
                walk(require_https(child_url), path)
            elif attrs['kind'] == 'file':
                if str(path) in seen_paths:
                    raise ValueError(f'Duplicate OSF target path: {path}')
                seen_paths.add(str(path))
                files.append(RemoteFile.from_osf(item, path))
            else:
                raise ValueError(f'Unsupported OSF entry kind: {attrs["kind"]}')

    walk(API_ROOT, PurePosixPath())
    if not files:
        raise ValueError('No files matched the selection; check --tasks, --kind and --only')
    return sorted(files, key=lambda entry: entry.path)


def local_path(root: Path, remote: RemoteFile) -> Path:
    target = root.joinpath(*safe_parts(remote.path))
    # Do not follow local symlinks, including ones leading back inside the root.
    current = root
    for part in safe_parts(remote.path):
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Refusing symlink in dataset target: {current}')
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Target escapes the destination: {target}')
    return target


def checksum(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_status(path: Path, remote: RemoteFile, size_only=False) -> str:
    if not path.exists():
        return 'missing'
    if not path.is_file():
        raise ValueError(f'Expected a regular file at {path}')
    if path.stat().st_size != remote.size:
        return 'mismatch'
    if not size_only and remote.digest and checksum(path, remote.algorithm) != remote.digest:
        return 'mismatch'
    return 'ok'


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write('\n')
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def partial_paths(target: Path) -> tuple[Path, Path]:
    return target.with_name('.' + target.name + '.zuco.part'), target.with_name('.' + target.name + '.zuco.part.json')


def partial_size(target: Path, remote: RemoteFile) -> int:
    part, sidecar = partial_paths(target)
    if part.is_symlink() or sidecar.is_symlink():
        raise ValueError(f'Refusing symlink in partial download for {target}')
    try:
        identity = json.loads(sidecar.read_text())
        size = part.stat().st_size
    except (FileNotFoundError, ValueError):
        return 0
    return size if identity == asdict(remote) and 0 <= size <= remote.size else 0


def download_file(client: OSFClient, remote: RemoteFile, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    part, sidecar = partial_paths(target)
    offset = partial_size(target, remote)
    if not offset:
        # A partial belonging to a different remote version must not be appended.
        with part.open('wb'):
            pass
    atomic_json(sidecar, asdict(remote))
    resumed = offset > 0
    for attempt in range(client.retries + 1):
        try:
            offset = part.stat().st_size
            if offset < remote.size:
                headers = {'Range': f'bytes={offset}-'} if offset else {}
                with client.open(remote.url, headers) as response:
                    status = response.status
                    if status == 206:
                        content_range = response.headers.get('Content-Range', '')
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
                        if not match or tuple(map(int, match.groups())) != (offset, remote.size - 1, remote.size):
                            raise ValueError(f'Unexpected Content-Range for {remote.path}: {content_range!r}')
                        resumed = offset > 0
                    elif status == 200:
                        # The remote server may ignore Range. Restart instead of
                        # duplicating an already downloaded prefix.
                        if offset:
                            log('  Server ignored Range; restarting this file from the beginning.')
                        offset = 0
                        resumed = False
                    else:
                        raise ValueError(f'Unexpected download HTTP status {status}')
                    if response.headers.get('Content-Encoding', 'identity') != 'identity':
                        raise ValueError('Unexpected compressed transfer; byte offsets would be invalid')
                    content_length = response.headers.get('Content-Length')
                    if content_length is not None and int(content_length) != remote.size - offset:
                        raise ValueError(f'Unexpected Content-Length for {remote.path}')
                    last_progress = time.monotonic()
                    written = offset
                    with part.open('ab' if offset else 'wb') as stream:
                        while True:
                            chunk = response.read(CHUNK_SIZE)
                            if not chunk:
                                break
                            if written + len(chunk) > remote.size:
                                raise ValueError(f'Download exceeds published size: {remote.path}')
                            stream.write(chunk)
                            written += len(chunk)
                            if time.monotonic() - last_progress >= 10:
                                log(f'  {human_size(written)} / {human_size(remote.size)} ({100 * written / max(remote.size, 1):.1f}%)')
                                last_progress = time.monotonic()
            if part.stat().st_size != remote.size:
                raise ConnectionError(f'Incomplete download: {remote.path}')
            if remote.digest and checksum(part, remote.algorithm) != remote.digest:
                # Keep the previous final file untouched, discard only the bad
                # staged content so the next attempt starts from zero.
                with part.open('wb'):
                    pass
                raise ConnectionError(f'{remote.algorithm} mismatch: {remote.path}')
            os.replace(part, target)
            sidecar.unlink(missing_ok=True)
            return 'resumed' if resumed else 'downloaded'
        except HTTPError as exc:
            if exc.code == 416:
                with part.open('wb'):
                    pass
            elif exc.code not in RETRYABLE:
                raise
            if attempt == client.retries:
                raise
            client.pause(attempt, exc)
        except NETWORK_ERRORS as exc:
            if attempt == client.retries:
                raise
            client.pause(attempt, exc)
    raise AssertionError('unreachable')


@contextmanager
def download_lock(root: Path):
    # Both target systems are Unix (macOS and Linux). The OS releases flock
    # automatically even after an interrupted/killed process.
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / '.zuco-download.lock'
    if lock_path.is_symlink():
        raise ValueError(f'Refusing symlink lock: {lock_path}')
    with lock_path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Another ZuCo download is running in {root}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run(args, client: OSFClient) -> int:
    root = args.output_dir.expanduser().resolve()
    task_names = set(TASKS.values()) if 'ALL' in args.tasks else {TASKS[name] for name in args.tasks}
    log('Source: https://osf.io/2urht/ (ZuCo 2.0)')
    log(f'Destination: {root}')
    plan = build_plan(client, task_names, args.kind, args.only)
    total = sum(entry.size for entry in plan)
    log(f'Selected: {len(plan)} files, {human_size(total)}')
    statuses = []
    for index, entry in enumerate(plan, 1):
        target = local_path(root, entry)
        status = file_status(target, entry, args.size_only)
        statuses.append(status)
        log(f'[{index}/{len(plan)}] {status.upper():8} {entry.path} ({human_size(entry.size)})')
    counts = Counter(statuses)
    missing = counts['missing'] + counts['mismatch']
    unchecked = sum(not entry.digest for entry in plan)
    if args.size_only or unchecked:
        log(f'NOTE: size-only verification for {len(plan) if args.size_only else unchecked} files (no content integrity guarantee).')
    log(f'Present and matching: {counts["ok"]}; missing: {counts["missing"]}; mismatched: {counts["mismatch"]}')
    if args.check_only:
        return 2 if missing else 0
    required = sum(entry.size - partial_size(local_path(root, entry), entry)
                   for entry, status in zip(plan, statuses) if status != 'ok')
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    log(f'Download remaining: {human_size(required)}; free on target disk: {human_size(shutil.disk_usage(ancestor).free)}')
    if args.dry_run:
        log('Dry run: no files or directories written.')
        return 0

    with download_lock(root):
        # Recheck while holding the lock: another process may have completed
        # between our initial inspection and acquiring the lock.
        work = []
        for entry in plan:
            target = local_path(root, entry)
            if file_status(target, entry, args.size_only) != 'ok':
                work.append((entry, target))
        required = sum(entry.size - partial_size(target, entry) for entry, target in work)
        free = shutil.disk_usage(root).free
        log(f'Download/staging space needed: {human_size(required)}; free: {human_size(free)}')
        if required and free < required + 32 * CHUNK_SIZE:
            raise OSError('Insufficient free space for the selected downloads and staging files')
        manifest_path = root / '.zuco-download-manifest.json'
        if manifest_path.is_symlink():
            raise ValueError(f'Refusing symlink manifest: {manifest_path}')
        manifest = {
            'source': f'https://osf.io/{PROJECT}/',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'selection': {'tasks': args.tasks, 'kind': args.kind, 'only': args.only},
            'files': [asdict(entry) for entry in plan],
            'completed': False,
        }
        atomic_json(manifest_path, manifest)
        transferred = Counter()
        for index, (entry, target) in enumerate(work, 1):
            log(f'Download [{index}/{len(work)}] {entry.path}')
            transferred[download_file(client, entry, target)] += 1
        manifest['completed'] = True
        manifest['verification'] = 'size-only-existing' if args.size_only else 'published-checksum-when-available'
        atomic_json(manifest_path, manifest)
        log(f'Complete: {len(plan) - len(work)} skipped, {transferred["downloaded"]} downloaded, {transferred["resumed"]} resumed.')
        log(f'Manifest: {manifest_path}')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Download/check the official ZuCo 2.0 dataset. Existing files are verified and skipped; interrupted downloads can resume. No pip packages required (Linux/macOS).')
    parser.add_argument('--output-dir', type=Path, default=Path.cwd() / 'ZuCo2.0', help='Dataset destination (default: ./ZuCo2.0)')
    parser.add_argument('--tasks', nargs='+', choices=[*TASKS, 'ALL'], default=['ALL'], help='Default: both tasks (NR, TSR); shared folders are included')
    parser.add_argument('--kind', choices=['all', *KINDS], default='matlab', help='Task data to download; shared folders/task metadata remain included')
    parser.add_argument('--only', nargs='+', default=[], metavar='REMOTE_PATH', help='Restrict to exact remote files or folder prefixes, e.g. "task_materials"')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='List remote/local state and sizes without writing or downloading content')
    modes.add_argument('--check-only', action='store_true', help='Verify existing files without downloads/writes; exit 2 if missing or mismatched')
    parser.add_argument('--size-only', action='store_true', help='Faster existing-file check using size only (weaker than default checksum verification)')
    parser.add_argument('--timeout', type=float, default=60, help='Network timeout in seconds')
    parser.add_argument('--retries', type=int, default=4, help='Retries after temporary network errors')
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.retries < 0:
        parser.error('--timeout must be positive and --retries nonnegative')
    if 'ALL' in args.tasks and len(args.tasks) > 1:
        parser.error('Use ALL alone, or list NR TSR')
    try:
        return run(args, OSFClient(args.timeout, args.retries))
    except KeyboardInterrupt:
        log('\nInterrupted. Run the same command again to resume staged downloads.')
        return 130
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
