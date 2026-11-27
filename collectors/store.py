"""Append-only, day-partitioned gzip CSV streams under ~/.cryptobotslab/collect/<stream>/<YYYY-MM-DD>.csv.gz.

Rows are buffered in memory and flushed in one gzip member at a time (every
`flush_s` seconds or `max_rows` rows), so a crash loses at most one flush
interval. Multi-member gzip files read back transparently with pandas.
Columns are fixed per stream; unknown keys are dropped, missing ones blank.
"""
import csv
import gzip
import io
import os
import threading
import time
from datetime import datetime, timezone


def collect_root():
    return os.environ.get("LAB_COLLECT_ROOT") or os.path.join(os.path.expanduser("~"), ".cryptobotslab", "collect")


def stream_dir(stream):
    d = os.path.join(collect_root(), stream)
    os.makedirs(d, exist_ok=True)
    return d


def day_of(ts_s):
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d")


class Stream:
    def __init__(self, name, columns, flush_s=60, max_rows=50_000):
        self.name, self.columns = name, list(columns)
        self.flush_s, self.max_rows = flush_s, max_rows
        self._rows, self._lock, self._last = [], threading.Lock(), time.time()
        self.written = 0

    def add(self, row):
        with self._lock:
            self._rows.append(row)
            due = len(self._rows) >= self.max_rows or time.time() - self._last >= self.flush_s
        if due:
            self.flush()

    def flush(self):
        with self._lock:
            rows, self._rows, self._last = self._rows, [], time.time()
        if not rows:
            return
        by_day = {}
        for r in rows:
            by_day.setdefault(day_of(float(r.get("ts", time.time()))), []).append(r)
        for day, rs in by_day.items():
            path = os.path.join(stream_dir(self.name), f"{day}.csv.gz")
            new = not os.path.exists(path)
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=self.columns, extrasaction="ignore", lineterminator="\n")
            if new:
                w.writeheader()
            w.writerows(rs)
            data = buf.getvalue().encode("utf-8")
            for i in range(10):              # tolerate brief AV/indexer locks
                try:
                    with gzip.open(path, "ab") as f:
                        f.write(data)
                    break
                except PermissionError:
                    time.sleep(0.2 * (i + 1))
            self.written += len(rs)


def read_gz_tolerant(path):
    """Bytes of every complete gzip member; a member torn by a hard kill is
    decoded as far as it goes and its trailing partial line dropped."""
    import zlib
    raw = open(path, "rb").read()
    out, torn = [], False
    while raw:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            out.append(d.decompress(raw))
        except zlib.error:
            torn = True
            break
        if not d.eof:
            torn = True
            break
        raw = d.unused_data
    data = b"".join(out)
    if torn and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
    return data


def read_stream(stream, start_day=None, end_day=None):
    """Concatenate a stream's daily files (inclusive day bounds, 'YYYY-MM-DD')."""
    import pandas as pd
    d = os.path.join(collect_root(), stream)
    if not os.path.isdir(d):
        return pd.DataFrame()
    frames = []
    for f in sorted(os.listdir(d)):
        day = f[:10]
        if not f.endswith(".csv.gz") or (start_day and day < start_day) or (end_day and day > end_day):
            continue
        data = read_gz_tolerant(os.path.join(d, f))
        if data.strip():
            frames.append(pd.read_csv(io.BytesIO(data), low_memory=False))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
