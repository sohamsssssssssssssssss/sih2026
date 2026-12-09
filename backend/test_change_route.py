"""SATQUERY_CHANGE: two optical scenes on one 10 m grid route to the CHANGE-V2 map; everything else is unchanged."""
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from backend.config import AskConfig
from backend.ask_service import AskService
from backend.main import app
from backend.test_ask import ask
from core.registry import ToolRegistry
from core.tools import change_v2 as C
from core.tools.change_v2 import ChangeV2Tool

BANDS = ('B02', 'B03', 'B04', 'B08')
needs_checkpoint = pytest.mark.skipif(not (C.DEFAULT_DIR / 'change-v2.pt').is_file(), reason='change checkpoint absent')


def scene_tif(seed, *, origin=(500000, 2400000), size=96, bands=BANDS, pixel=10, cloud=None):
    rng = np.random.default_rng(seed)
    with MemoryFile() as memory:
        with memory.open(driver='GTiff', width=size, height=size, count=len(bands), dtype='float32', crs='EPSG:32643',
                         transform=from_origin(*origin, pixel, pixel)) as dst:
            dst.write((1500 + rng.normal(0, 300, (len(bands), size, size))).clip(0, 10000).astype('float32'))
            for i, name in enumerate(bands, 1):
                dst.set_band_description(i, name); dst.update_tags(i, units='reflectance_x1e4')
            if cloud is not None: dst.update_tags(cloud_pct=str(cloud))
        return memory.read()


@pytest.fixture
def api(tmp_path, monkeypatch):
    reg = ToolRegistry()
    reg.register(ChangeV2Tool())
    svc = AskService(AskConfig(data_dir=tmp_path / 'data', trace_dir=tmp_path / 'trace', timeout=120), reg)
    monkeypatch.setattr(app.state, 'ask_service', svc, raising=False)
    with TestClient(app) as client:
        yield client, svc
    svc.close()


def up(client, data):
    r = client.post('/scenes', files={'file': ('s.tif', data, 'image/tiff')})
    assert r.status_code == 201, r.text
    return r.json()['upload_id']


def pair(client, a=1, b=2, **kw):
    return up(client, scene_tif(a)), up(client, scene_tif(b, **kw))


def change(client, one, two, question='What changed between these scenes?'):
    return ask(client, one, question, second_scene_ref=two).json()


def test_flag_off_two_scene_questions_refuse_as_today(api):
    client, _ = api
    a = change(client, *pair(client))
    assert a['status'] == 'refused' and a['refusal_reason'] == 'not_answerable'
    assert not any('change_v2' in e['summary'] for e in a['evidence'])


@needs_checkpoint
def test_flag_on_answers_from_map_with_label_overlay_and_trace(api, monkeypatch):
    monkeypatch.setenv('SATQUERY_CHANGE', '1')
    client, svc = api
    a = change(client, *pair(client))
    assert a['status'] == 'low_confidence' and a['confidence'] is None and a['primary']['tool'] == 'change_v2', a
    assert C.DOMAIN in a['text'] and 'validated domain' not in a['text'].replace('outside tested domain', '')
    overlay = next(e for e in a['evidence'] if e['kind'] == 'mask')
    assert overlay['summary']['overlay_png'].startswith('data:image/png;base64,') and overlay['summary']['domain'] == C.DOMAIN
    events = svc.verified_trace(a['trace_id'])['events']
    t = next(e for e in events if e.get('outcome') == 'change_v2')
    assert t['tool'] == 'change_v2' and t['checkpoint_sha256'] == C.CHECKPOINT_SHA256
    assert t['gate_commits'] == list(C.GATE_COMMITS) and t['results_commit'] == C.RESULTS_COMMIT
    assert t['repro_code_commit'] == C.REPRO_CODE_COMMIT and t['changed_pct_threshold'] == 1.0
    assert len(t['scene_ids']) == 2 and all(t['scene_ids']) and t['scene_ids'][0] != t['scene_ids'][1]


@needs_checkpoint
def test_identical_scenes_show_about_zero_change(api, monkeypatch):
    monkeypatch.setenv('SATQUERY_CHANGE', '1')
    client, _ = api
    one, two = up(client, scene_tif(1)), up(client, scene_tif(1))
    a = change(client, one, two, 'Did the area change?')
    assert a['primary']['value']['percent_changed'] < 1.0 and a['primary']['value']['changed'] is False


@needs_checkpoint
def test_swapped_scenes_and_rewordings_give_the_same_answer(api, monkeypatch):
    monkeypatch.setenv('SATQUERY_CHANGE', '1')
    client, _ = api
    one, two = pair(client)
    base = change(client, one, two)['primary']['value']
    for question in ('Did the area change?', 'Has anything changed since the first image?', 'What percent of the area changed?'):
        assert change(client, one, two, question)['primary']['value'] == base
    assert change(client, two, one)['primary']['value'] == base


@pytest.mark.parametrize('kw', [{'origin': (500100, 2400000)}, {'size': 80}])
def test_misaligned_grids_refuse(api, monkeypatch, kw):
    monkeypatch.setenv('SATQUERY_CHANGE', '1')
    client, _ = api
    a = change(client, up(client, scene_tif(1)), up(client, scene_tif(2, **kw)))
    assert a['status'] == 'refused' and a['refusal_reason'] == 'not_answerable'
    assert any(e['summary'].get('change_v2') == 'grid_mismatch' for e in a['evidence'])


def test_wrong_resolution_or_bands_refuse(api, monkeypatch):
    monkeypatch.setenv('SATQUERY_CHANGE', '1')
    client, _ = api
    coarse = change(client, up(client, scene_tif(1, pixel=20)), up(client, scene_tif(2, pixel=20)))
    assert coarse['status'] == 'refused' and any(e['summary'].get('change_v2') == 'not_10m' for e in coarse['evidence'])
    three = change(client, up(client, scene_tif(1, bands=BANDS[:3])), up(client, scene_tif(2, bands=BANDS[:3])))
    assert three['status'] == 'refused' and any(e['summary'].get('change_v2') == 'bands_missing' for e in three['evidence'])


def test_hash_mismatch_fails_closed(tmp_path):
    (tmp_path / 'change-v2.pt').write_bytes(b'not the pinned checkpoint')
    tool = ChangeV2Tool(tmp_path)
    with pytest.raises(ValueError, match='pinned SHA-256'):
        tool._load()
    assert tool._loaded == {}


@needs_checkpoint
def test_one_flipped_byte_fails_closed(tmp_path):
    data = bytearray((C.DEFAULT_DIR / 'change-v2.pt').read_bytes()); data[-5] ^= 1
    (tmp_path / 'change-v2.pt').write_bytes(bytes(data))
    with pytest.raises(ValueError, match='pinned SHA-256'):
        ChangeV2Tool(tmp_path)._load()
