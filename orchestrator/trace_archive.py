"""Archive the hash-chained trace before the finale and keep the history linked.

`archive` moves a verified trace file to <trace dir>/archive/, writes its final record hash, record count and
file SHA-256 next to it, and starts a new chain whose first record (phase "archive_link") stores that final
hash and the archive's path. `verify` checks the current chain and follows every archive link back.

    .venv/bin/python -m orchestrator.trace_archive archive   # backend must be stopped
    .venv/bin/python -m orchestrator.trace_archive verify
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

from orchestrator import trace

LINK_PHASE = "archive_link"
BACKEND = ("127.0.0.1", 8000)


def _strict_chain(path: Path) -> list[dict]:
    """Every line complete and the whole chain verified; raises TraceIntegrityError otherwise."""
    chain, _ = trace._parse_trace(path.read_bytes(), allow_tail_repair=False)
    verified, message = trace._verify(chain)
    if not verified:
        raise trace.TraceIntegrityError(f"{path.name}: {message}")
    return chain


def link_of(chain: list[dict]) -> dict | None:
    """The archive a chain continues from, read from its first record."""
    first = chain[0] if chain else {}
    if first.get("phase") != LINK_PHASE:
        return None
    return {k: first[k] for k in ("archived_path", "archived_final_hash", "archived_records")}


def backend_running(address=BACKEND) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(address) == 0


def archive(trace_path: Path) -> dict:
    """Move a verified trace to archive/ and start a new chain linked to it. Refuses while the backend runs."""
    if backend_running():
        raise RuntimeError("Stop the backend before archiving the trace (port 8000 is in use).")
    chain = _strict_chain(trace_path)
    if not chain:
        raise RuntimeError("The trace is empty; nothing to archive.")
    folder = trace_path.parent / "archive"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = folder / f"trace-{stamp}.jsonl"
    if target.exists():
        raise RuntimeError(f"{target} already exists.")
    summary = {"final_record_hash": chain[-1]["record_hash"], "record_count": len(chain),
               "file_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
               "archived_at": datetime.now(timezone.utc).isoformat(), "file": target.name}
    os.replace(trace_path, target)
    target.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    trace._fsync_directory(folder)
    trace._fsync_directory(trace_path.parent)
    saved = trace.TRACE_PATH, list(trace._TRACE), trace._LOADED_PATH
    try:  # the genesis of the new chain is an ordinary chained record
        trace.TRACE_PATH, trace._TRACE[:], trace._LOADED_PATH = trace_path, [], None
        genesis = trace.append_record({"trace_id": "archive-link", "phase": LINK_PHASE,
                                       "archived_path": str(target.relative_to(trace_path.parent)),
                                       "archived_final_hash": summary["final_record_hash"],
                                       "archived_records": summary["record_count"]})
    finally:
        trace.TRACE_PATH, trace._TRACE[:], trace._LOADED_PATH = saved[0], saved[1], saved[2]
    return {**summary, "archive": str(target), "genesis_hash": genesis["record_hash"]}


def verify(trace_path: Path) -> list[str]:
    """Verify the current chain, then each linked archive: its chain, its final hash and count against the
    link, and its sidecar. Returns one line per file; raises TraceIntegrityError on the first failure."""
    lines, path = [], trace_path
    chain = _strict_chain(path)
    lines.append(f"{path.name}: chain verified ({len(chain)} records)")
    while (link := link_of(chain)) is not None:
        path = trace_path.parent / link["archived_path"]
        if not path.is_file():
            raise trace.TraceIntegrityError(f"Linked archive {link['archived_path']} is missing")
        chain = _strict_chain(path)
        if chain[-1]["record_hash"] != link["archived_final_hash"] or len(chain) != link["archived_records"]:
            raise trace.TraceIntegrityError(f"{path.name}: final hash or record count differs from the link")
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sidecar.get("file_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise trace.TraceIntegrityError(f"{path.name}: file SHA-256 differs from its sidecar")
        lines.append(f"{link['archived_path']}: chain verified ({len(chain)} records), "
                     f"final hash {link['archived_final_hash'][:12]} matches the link")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("archive", "verify"))
    parser.add_argument("--trace-dir", type=Path, help="Defaults to the backend's trace directory.")
    args = parser.parse_args(argv)
    if args.trace_dir is None:
        from backend.config import AskConfig
        args.trace_dir = AskConfig().trace_dir
    trace_path = args.trace_dir / "trace.jsonl"
    try:
        if args.command == "archive":
            result = archive(trace_path)
            print(f"Archived {result['record_count']} records to {result['archive']}")
            print(f"Final hash {result['final_record_hash']}; new chain starts with {result['genesis_hash']}")
        else:
            print("\n".join(verify(trace_path)))
    except (RuntimeError, OSError, ValueError) as error:  # TraceIntegrityError is a RuntimeError
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
