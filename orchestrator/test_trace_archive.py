import json

import pytest

from orchestrator import trace, trace_archive
from orchestrator.trace_archive import archive, link_of, verify


@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_archive, "backend_running", lambda address=None: False)
    path = tmp_path / "trace.jsonl"
    monkeypatch.setattr(trace, "TRACE_PATH", path)
    monkeypatch.setattr(trace, "_TRACE", [])
    monkeypatch.setattr(trace, "_LOADED_PATH", None)
    for i in range(5):
        trace.append_record({"trace_id": f"t{i}", "phase": "config", "n": i})
    return path


def use(path):
    trace.TRACE_PATH, trace._TRACE[:], trace._LOADED_PATH = path, [], None


def test_archive_starts_a_linked_chain_that_verifies(chain):
    final = trace.records()[-1]["record_hash"]
    result = archive(chain)
    archived = chain.parent / "archive" / result["archive"].rsplit("/", 1)[-1]
    sidecar = json.loads(archived.with_suffix(".json").read_text())
    assert sidecar["final_record_hash"] == final and sidecar["record_count"] == 5
    new = [json.loads(line) for line in chain.read_text().splitlines()]
    assert len(new) == 1 and new[0]["prev_hash"] == ""
    assert link_of(new) == {"archived_path": f"archive/{archived.name}", "archived_final_hash": final, "archived_records": 5}
    use(chain)
    assert trace.verify_chain() == (True, "Chain verified (1 records)")
    trace.append_record({"trace_id": "after", "phase": "config"})  # the new chain keeps growing normally
    assert verify(chain) == ["trace.jsonl: chain verified (2 records)",
                             f"archive/{archived.name}: chain verified (5 records), final hash {final[:12]} matches the link"]


def test_verify_route_reports_the_linked_archive(chain):
    from backend.routes.traces import verify_traces
    assert "linked_archive" not in verify_traces().model_dump(exclude_none=True)
    result = archive(chain)
    use(chain)
    reply = verify_traces()
    assert reply.verified and reply.linked_archive["archived_final_hash"] == result["final_record_hash"]


@pytest.mark.parametrize("damage", ["edit", "truncate", "drop_sidecar_match"])
def test_tampering_with_the_archive_is_detected(chain, damage):
    archived = chain.parent / "archive" / archive(chain)["archive"].rsplit("/", 1)[-1]
    lines = archived.read_text().splitlines(keepends=True)
    if damage == "edit":
        archived.write_text("".join(lines).replace('"n": 2', '"n": 7'))
    elif damage == "truncate":  # still a valid chain on its own: only the link catches it
        archived.write_text("".join(lines[:-1]))
    else:
        sidecar = archived.with_suffix(".json")
        sidecar.write_text(sidecar.read_text().replace(json.loads(sidecar.read_text())["file_sha256"], "0" * 64))
    with pytest.raises(trace.TraceIntegrityError):
        verify(chain)


def test_archiving_twice_links_back_through_both(chain):
    archive(chain)
    use(chain)
    trace.append_record({"trace_id": "second", "phase": "config"})
    second = archive(chain)
    use(chain)
    lines = verify(chain)
    second_name = second["archive"].rsplit("/", 1)[-1]
    assert len(lines) == 3 and lines[0] == "trace.jsonl: chain verified (1 records)"
    assert lines[1].startswith(f"archive/{second_name}: chain verified (2 records)")  # link record + "second"
    assert lines[2].endswith("matches the link") and "(5 records)" in lines[2]


def test_refuses_while_the_backend_runs_and_leaves_the_trace(chain, monkeypatch):
    monkeypatch.setattr(trace_archive, "backend_running", lambda address=None: True)
    before = chain.read_bytes()
    with pytest.raises(RuntimeError, match="Stop the backend"):
        archive(chain)
    assert chain.read_bytes() == before and not (chain.parent / "archive").exists()


def test_refuses_a_broken_chain(chain):
    chain.write_text(chain.read_text().replace('"n": 1', '"n": 9'))
    with pytest.raises(trace.TraceIntegrityError):
        archive(chain)
    assert not (chain.parent / "archive").exists()
