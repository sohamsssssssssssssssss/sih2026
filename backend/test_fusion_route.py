"""SATQUERY_FUSION: cloudy S1+S2 land cover routes to late fusion; everything else is unchanged."""
import json
import shutil

from fastapi.testclient import TestClient
import pytest

from backend.config import AskConfig
from backend.ask_service import AskService
from backend.main import app
from backend.test_ask import ask, tiff, upload
from core.registry import ToolRegistry
from core.tools import fusion_landcover as F
from core.tools.fusion_landcover import FusionLandcoverTool
from core.tools.landcover import LandcoverTool
from orchestrator import trace

S1S2 = ('VV', 'VH', 'B02', 'B03', 'B04', 'B08')
needs_checkpoints = pytest.mark.skipif(not (F.DEFAULT_DIR / 's1.pt').is_file(), reason='fusion checkpoints absent')
QUESTION = 'What is the land cover?'


@pytest.fixture
def service(tmp_path, monkeypatch):
    reg = ToolRegistry()
    reg.register(LandcoverTool()); reg.register(FusionLandcoverTool())
    svc = AskService(AskConfig(data_dir=tmp_path / 'data', trace_dir=tmp_path / 'trace', timeout=60), reg)
    monkeypatch.setattr(app.state, 'ask_service', svc, raising=False)
    with TestClient(app) as client:
        yield client, svc
    svc.close()


def scene(client, bands=S1S2, cloud=80):
    return upload(client, tiff(bands=bands, units='mixed', cloud=cloud))


def gate_tools(svc, client, ref, question=QUESTION):
    """The tool the gate selects, read from the answer trace without running inference."""
    answer = ask(client, ref, question).json()
    keep = lambda e: {k: v for k, v in e.items() if k not in ('trace_id', 'prev_hash', 'record_hash')}
    return answer, [keep(e) for e in svc.verified_trace(answer['trace_id'])['events'] if e.get('rule') == 'cloud']


@needs_checkpoints
def test_flag_on_cloudy_s1s2_answers_from_fusion_with_label_and_trace(service, monkeypatch):
    monkeypatch.setenv('SATQUERY_FUSION', '1')
    client, svc = service
    a = ask(client, scene(client), QUESTION).json()
    assert a['status'] == 'low_confidence' and a['confidence'] is None, a
    assert a['primary']['tool'] == 'fusion_landcover'
    assert F.DOMAIN in a['text'] and 'validated on BigEarthNet Europe, simulated cloud' in a['text']
    assert 'validated domain' not in a['text'].lower().replace('outside tested domain', '')
    assert set(a['primary']['value']['scores']) == set(F.CLASSES)
    assert not any('confidence' in k for k in a['primary']['value'])
    events = svc.verified_trace(a['trace_id'])['events']
    fusion = next(e for e in events if e.get('outcome') == 'fusion')
    assert fusion['tool'] == 'fusion_landcover' and fusion['s1_checkpoint_sha256'] == F.CHECKPOINT_SHA256['s1']
    assert fusion['s2_checkpoint_sha256'] == F.CHECKPOINT_SHA256['s2'] and fusion['gate_commit'] == F.GATE_COMMIT == 'f2cf37557a5551e3a74904cfb435fa12aecdbede'
    assert fusion['results_commit'] == F.RESULTS_COMMIT == 'fcc0fb309e38056264b19689971bd67df9dac145'
    assert fusion['triggering_cloud_pct'] == 80 and fusion['s1_scene_id'] and fusion['s2_scene_id']
    assert any(e.get('outcome') == 'fusion_route' for e in events)


def test_flag_on_cloudy_without_s1_refuses_as_today(service, monkeypatch):
    monkeypatch.setenv('SATQUERY_FUSION', '1')
    client, svc = service
    a = ask(client, scene(client, bands=('B02', 'B03', 'B04', 'B08')), QUESTION).json()
    assert a['status'] == 'refused' and a['refusal_reason'] == 'cloud'


def test_flag_on_clear_scene_takes_the_unchanged_path(service, monkeypatch):
    monkeypatch.setenv('SATQUERY_FUSION', '1')
    client, svc = service
    _, cloud = gate_tools(svc, client, scene(client, cloud=10))
    assert {e['outcome'] for e in cloud} == {'pass'}


def test_flag_off_cloudy_s1s2_keeps_the_s1_reroute(service):
    client, svc = service
    _, cloud = gate_tools(svc, client, scene(client))
    assert cloud[0]['outcome'] == 'reroute' and cloud[0]['tool'] == 'landcover' and cloud[0]['mode'] == 'S1'
    assert not any(e['outcome'] == 'fusion_route' for e in cloud)


def test_flag_on_non_landcover_cloudy_question_unchanged(service, monkeypatch):
    client, svc = service
    ref = scene(client)
    off = gate_tools(svc, client, ref, 'Map flood water')[1]
    monkeypatch.setenv('SATQUERY_FUSION', '1')
    assert gate_tools(svc, client, ref, 'Map flood water')[1] == off


def test_hash_mismatch_fails_closed(tmp_path):
    for name in ('s1.pt', 's2.pt'):
        (tmp_path / name).write_bytes(b'not the pinned checkpoint')
    tool = FusionLandcoverTool(tmp_path)
    with pytest.raises(ValueError, match='pinned SHA-256'):
        tool._load('s1s2')
    assert tool._loaded == {}


@needs_checkpoints
def test_one_tampered_checkpoint_fails_closed(tmp_path):
    shutil.copy(F.DEFAULT_DIR / 's2.pt', tmp_path / 's2.pt')
    data = bytearray((F.DEFAULT_DIR / 's1.pt').read_bytes()); data[-5] ^= 1
    (tmp_path / 's1.pt').write_bytes(bytes(data))
    with pytest.raises(ValueError, match='pinned SHA-256'):
        FusionLandcoverTool(tmp_path)._load('s1s2')
