from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import get_args

from fastapi.testclient import TestClient
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from backend.main import app
from backend.ask_service import AskService
from backend.config import AskConfig
from backend.routes.ask import PackRef
from core.gate import GateDecision, Thresholds
from core.registry import ToolNeeds, ToolRegistry
from core.schema import Evidence, RefusalReason, ToolResult
from orchestrator import trace


class FakeTool:
    name='flood-otsu';version='fake-v1';needs=ToolNeeds(sensors=('S1',),bands=('VH',))
    def __init__(self): self.calls=0
    def run(self,scene,query,pixels):
        self.calls+=1
        return ToolResult(tool=self.name,tool_version=self.version,value={'answer':'Fake result'},latency_ms=1)


def tiff(*,bands=('VV','VH'),units='dB',crs='EPSG:32643',cloud=None,nodata=-9999,all_nodata=False,size=120):
    with MemoryFile() as memory:
        with memory.open(driver='GTiff',width=size,height=size,count=len(bands),dtype='float32',
                         crs=crs,transform=from_origin(500000,2400000,10,10),nodata=nodata) as dst:
            data=np.full((len(bands),size,size),-20,dtype=np.float32)
            if all_nodata: data[:]=nodata
            dst.write(data)
            for i,name in enumerate(bands,1):
                if name is not None: dst.set_band_description(i,name)
                unit='dB' if name in ('VV','VH') else 'reflectance_x1e4'
                if units is not None: dst.update_tags(i,units=unit if units=='mixed' else units)
            if cloud is not None: dst.update_tags(cloud_pct=str(cloud))
        return memory.read()


@pytest.fixture
def api(tmp_path,monkeypatch):
    status=tmp_path/'status.json';evidence=tmp_path/'evidence.json';evidence.write_text('{}')
    status.write_text(json.dumps({'schema_version':1,'tools':{'flood-otsu':{
        'status':'validated','evidence_refs':[{'commit':'1'*40,'results':'evidence.json'}]}}}))
    reg=ToolRegistry(status,tmp_path);tool=reg.register(FakeTool())
    config=AskConfig(data_dir=tmp_path/'data',trace_dir=tmp_path/'trace',timeout=2)
    service=AskService(config,reg)
    monkeypatch.setattr(app.state,'ask_service',service,raising=False)
    with TestClient(app) as client:
        yield client,service,tool
    service.close()


def upload(client,data=None):
    response=client.post('/scenes',files={'file':('scene.tif',data if data is not None else tiff(),'image/tiff')})
    assert response.status_code==201,response.text
    return response.json()['upload_id']


def upload_photo(client, mode="RGB", modality="unknown", image_format="PNG"):
    from io import BytesIO
    from PIL import Image

    data = BytesIO()
    Image.new(mode, (8, 8)).save(data, format=image_format)
    mime = f"image/{image_format.lower()}"
    response = client.post("/scenes", data={"modality": modality}, files={"file": ("synthetic", data.getvalue(), mime)})
    assert response.status_code == 201, response.text
    return response.json()["upload_id"]


def ask(client,ref,question='Map flood water',**extra):
    return client.post('/ask',json={'question':question,'scene_ref':ref,**extra})


def test_s2_fetch_allows_slow_tile_transfer(monkeypatch):
    from backend import fresh_scenes as fresh
    from rasterio.env import getenv

    item = {"id": "slow-s2", "properties": {"datetime": "2026-10-28T00:00:00Z", "eo:cloud_cover": 0,
                                           "earthsearch:boa_offset_applied": True},
            "assets": {key: {} for key in ("blue", "green", "red", "nir")}}
    monkeypatch.setattr(fresh, "_item_for", lambda client, body, point: item)

    def read_band(asset, point, sensor, needs_boa_offset):
        if int(getenv()["GDAL_HTTP_TIMEOUT"]) < 20:
            raise OSError("simulated 20-second tile transfer timed out")
        return np.ones((120, 120), dtype=np.float32), ("EPSG:32643", from_origin(500000, 2400000, 10, 10))

    monkeypatch.setattr(fresh, "_read_band", read_band)
    body = fresh.FreshRequest(place="Ludhiana", sensor="S2", start_date="2026-10-28")
    with MemoryFile(fresh.fetch_chip(None, body, (75.86, 30.9))) as buf, buf.open() as scene:
        assert scene.descriptions == ("B02", "B03", "B04", "B08")
        assert json.loads(scene.tags()["satquery_provenance"])["mode"] == "live"


@pytest.mark.parametrize("properties,delta", [
    ({"earthsearch:boa_offset_applied": True, "s2:processing_baseline": "05.10"}, 0),
    ({"earthsearch:boa_offset_applied": False, "s2:processing_baseline": "05.10"}, -1000),
    ({"s2:processing_baseline": "04.00"}, -1000),
    ({"earthsearch:boa_offset_applied": False, "s2:processing_baseline": "03.01"}, 0),
    ({"earthsearch:boa_offset_applied": False}, None),
    ({"earthsearch:boa_offset_applied": None, "s2:processing_baseline": "05.10"}, None),
    ({"s2:processing_baseline": "unknown"}, None),
])
def test_s2_fetch_boa_offset(monkeypatch, properties, delta):
    import rasterio
    from backend import fresh_scenes as fresh

    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/punjab-s2.tif"
    open_raster = rasterio.open
    with open_raster(fixture) as src:
        x, y = src.xy(60, 60)
        (lon,), (lat,) = rasterio.warp.transform(src.crs, "EPSG:4326", [x], [y])
        original = src.read(1).astype(np.float32)
    point = (lon, lat)
    body = fresh.FreshRequest(lon=lon, lat=lat, start_date="2026-10-28")
    asset = {"href": "https://example.invalid/asset.tif",
             "raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    item = {"id": "mock-s2", "properties": {"datetime": "2026-10-28T00:00:00Z", "eo:cloud_cover": 0,
                                           **properties},
            "assets": {key: asset for key in fresh.ASSETS["S2"].values()}}
    monkeypatch.setattr(fresh, "_item_for", lambda *args: item)

    def open_asset(path):
        assert delta is not None, "Unknown metadata must be rejected before reading the COG"
        assert path == "/vsicurl/" + asset["href"]
        return open_raster(fixture)

    monkeypatch.setattr(rasterio, "open", open_asset)
    if delta is None:
        with pytest.raises(fresh.ProviderError, match="BOA offset state is unknown"):
            fresh.fetch_chip(None, body, point)
        return
    with MemoryFile(fresh.fetch_chip(None, body, point)) as buf, buf.open() as scene:
        np.testing.assert_allclose(scene.read(), np.stack([original + delta] * 4), atol=0.001)


@pytest.mark.parametrize("patch_id,expected", [("ludhiana-s2", "built"), (None, "cropland")])
def test_europe_landcover_on_s2_demonstrations(api, patch_id, expected):
    from core.tools.landcover import LandcoverTool

    _, runtime, _ = api
    tool = LandcoverTool()
    checkpoint = Path(json.loads(tool.config_path.read_text())["checkpoints"]["s2"]).expanduser()
    if not checkpoint.is_file():
        pytest.skip("Europe S2 checkpoint is absent")
    if patch_id:
        scene = runtime.scenes.load(PackRef(pack_id="fresh-backups", patch_id=patch_id))
    else:
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/punjab-s2.tif"
        scene = runtime.scenes.raster(fixture.read_bytes())
    result = tool.run(scene.scene, None, scene.pixels("landcover", "S2", None))
    assert "scores" in result.value, result.value
    scores = result.value["scores"]
    assert expected in sorted(scores, key=scores.get, reverse=True)[:2], scores


def test_answered_and_trace_and_health(api):
    client,runtime,tool=api
    ref=upload(client);response=ask(client,ref)
    assert response.status_code==200,response.text
    a=response.json();assert a['status']=='answered' and a['confidence'] is None
    t=client.get('/trace/'+a['trace_id']).json()
    assert t['verified'] and t['events'] and all(e['trace_id']==a['trace_id'] for e in t['events'])
    assert client.get('/trace').json()['verified']
    h=client.get('/health').json()
    assert h['schema_version']=='1.3.0' and len(h['code_commit'])==40
    assert h['tools_loaded']=={'flood-otsu':['ready']} and tool.calls==1
    assert client.get('/capabilities').json()['tools'][0]['status']=='validated'


def test_experimental_always_low_confidence(api):
    client,runtime,tool=api
    tool.status=tool.status.model_copy(update={'status':'experimental_unvalidated'})
    a=ask(client,upload(client)).json()
    assert a['status']=='low_confidence' and a['confidence'] is None
    assert a['evidence'][-1]['summary']['label']=='experimental_unvalidated'


def test_warmup_and_demo_check_requests_are_marked_in_the_trace_and_the_chain_verifies(api):
    client,runtime,tool=api
    ref=upload(client)
    def config(answer):
        events=runtime.verified_trace(answer['trace_id'])['events']
        return next(e for e in events if e['phase']=='config')
    warm=client.post('/ask',json={'question':'Map flood water','scene_ref':ref},
                     headers={'X-SatQuery-Source':'warmup'}).json()
    judge=ask(client,ref).json()
    check=client.post('/ask',json={'question':'Map flood water','scene_ref':ref},
                      headers={'X-SatQuery-Source':'demo-check'}).json()
    other=client.post('/ask',json={'question':'Map flood water','scene_ref':ref},
                      headers={'X-SatQuery-Source':'judge'}).json()  # only the exact tooling values mark a trace
    assert warm['status']==judge['status']==check['status'] and warm['text']==judge['text']==check['text']
    assert config(warm)['source']=='warmup' and config(check)['source']=='demo-check'
    assert 'source' not in config(judge) and 'source' not in config(other)
    assert runtime.verified_trace()['verified']


@pytest.mark.parametrize('reason',get_args(RefusalReason))
def test_all_refusal_reasons_cross_api_boundary(api,monkeypatch,reason):
    client,runtime,tool=api
    def gate(query,scene,choice,registry,**kwargs):
        return GateDecision(None,'S1',reason,(Evidence(kind='text',summary={'rule':reason}),))
    monkeypatch.setattr('core.answer.evaluate',gate)
    a=ask(client,upload(client)).json()
    assert a['status']=='refused' and a['refusal_reason']==reason and a['confidence'] is None
    assert a['primary'] is None and tool.calls==0


@pytest.mark.parametrize('question,reason',[('What is the price?','not_answerable'),
                                         ('What changed since last year?','not_answerable')])
def test_actual_gate_refusals(api,question,reason):
    client,runtime,tool=api
    response=ask(client,upload(client),question)
    assert response.json()['refusal_reason']==reason and tool.calls==0


def test_tool_error_is_answer_and_only_class_is_traced(api):
    client,runtime,tool=api
    def fail(*args): raise RuntimeError('secret stack contents')
    tool.run=fail
    a=ask(client,upload(client)).json()
    assert a['refusal_reason']=='tool_error' and a['status']=='refused'
    assert 'secret' not in json.dumps(a)
    chain=client.get('/trace/'+a['trace_id']).json()
    assert any(e.get('error_type')=='RuntimeError' for e in chain['events'])
    assert 'secret' not in json.dumps(chain)


def test_adapter_error_result_becomes_tool_error(api):
    client,runtime,tool=api
    tool.run=lambda *args:ToolResult(tool=tool.name,tool_version=tool.version,
                                    value={'error':'internal secret','error_type':'ValueError'},latency_ms=0)
    a=ask(client,upload(client)).json()
    assert a['refusal_reason']=='tool_error' and a['primary'] is None
    assert any(e.get('error_type')=='ValueError' for e in client.get('/trace/'+a['trace_id']).json()['events'])


def test_timeout_keeps_lock_and_suppresses_late_answer(api):
    client,runtime,tool=api
    runtime.config=replace(runtime.config,timeout=0.03)
    active=0;maximum=0
    def slow(*args):
        nonlocal active,maximum
        active+=1;maximum=max(maximum,active)
        time.sleep(0.15)
        active-=1
        return ToolResult(tool=tool.name,tool_version=tool.version,value={'answer':'late'},latency_ms=150)
    tool.run=slow;ref=upload(client)
    first=ask(client,ref).json();second=ask(client,ref).json()
    assert first['refusal_reason']==second['refusal_reason']=='timeout'
    time.sleep(0.18)
    assert maximum==1
    for a in (first,second):
        events=client.get('/trace/'+a['trace_id']).json()['events']
        assert not any(e.get('status')=='answered' for e in events)


def test_trace_tamper_reverified_on_read_and_blocks_execution(api):
    client,runtime,tool=api
    ref=upload(client);a=ask(client,ref).json()
    path=runtime.config.trace_dir/'trace.jsonl'
    lines=path.read_text().splitlines();line=json.loads(lines[0]);line['source']='tampered'
    lines[0]=json.dumps(line);path.write_text('\n'.join(lines)+'\n')
    assert client.get('/trace/'+a['trace_id']).json()['verified'] is False
    assert ask(client,ref).status_code==503
    assert tool.calls==1


@pytest.mark.parametrize('data,reason',[(b'not a raster','still image'),
    (tiff(crs=None),'CRS'),(tiff(bands=(None,None)),'band'),
    (tiff(units=None),'units'),(tiff(bands=('banana','VH')),'band'),
    (tiff(all_nodata=True),'valid pixels')])
def test_upload_rejects(api,data,reason):
    client,_,_=api
    response=client.post('/scenes',files={'file':('bad.tif',data,'image/tiff')})
    assert response.status_code==422 and reason.lower() in response.text.lower()


def test_upload_size_and_decode_limits(api):
    client,runtime,_=api
    runtime.config=replace(runtime.config,upload_limit=4)
    runtime.scenes.config=runtime.config
    assert client.post('/scenes',files={'file':('large.tif',b'12345')}).status_code==413
    runtime.config=replace(runtime.config,upload_limit=200*1024**2,decoded_limit=4)
    runtime.scenes.config=runtime.config
    assert client.post('/scenes',files={'file':('large.tif',tiff())}).status_code==422


def test_invalid_and_unknown_refs(api):
    client,_,_=api
    for body in ({'question':' ','scene_ref':'bad'}, {'question':'Map water','scene_ref':{'pack_id':'x'}},
                 {'question':'Map water','scene_ref':'../../etc/passwd'}):
        assert client.post('/ask',json=body).status_code==422
    assert ask(client,'upload_'+'f'*32).status_code==404
    assert ask(client,{'pack_id':'unknown','patch_id':'0'}).status_code==404
    assert client.get('/trace/nonexistent').status_code==404


@pytest.mark.parametrize('question', ['What changed?', 'Map flood water'])
def test_pair_abstains_and_advertises_change_unavailability(api, question):
    client, _, tool = api
    ref = upload(client)
    response = ask(client, ref, question, second_scene_ref=ref)
    assert response.status_code == 200
    answer = response.json()
    assert answer['status'] == 'refused' and answer['refusal_reason'] == 'not_answerable'
    assert 'T18' in answer['text'] and tool.calls == 0
    capabilities = {row['capability']: row for row in client.get('/capabilities').json()['capabilities']}
    assert capabilities['change_vqa']['state'] == 'UNAVAILABLE'
    assert not capabilities['change_vqa']['available'] and 'T18' in capabilities['change_vqa']['reason']
    assert capabilities['flood']['available']


def test_temporal_refusal_does_not_require_second_scene_pixels(api):
    client, _, tool = api
    response = ask(client, upload(client), 'What changed?', second_scene_ref='upload_'+'f'*32)
    assert response.status_code == 200
    assert response.json()['refusal_reason'] == 'not_answerable'
    assert tool.calls == 0


def test_threshold_file_changes_gate_and_adapter_consistently(api):
    client,runtime,_=api
    runtime.thresholds=Thresholds(cloud_pct=20)
    # Count requires optical and has no authorized radar alternative.
    ref=upload(client,tiff(bands=('B02','B03','B04'),units='reflectance_x1e4',cloud=30))
    a=ask(client,ref,'Count cars').json()
    assert a['refusal_reason']=='cloud' and a['evidence'][-1]['needs_sensor']==['S1']


@pytest.mark.parametrize('bad',[{'cloud_pct':101},{'ood_std':float('inf')},{'india_bounds':[98,38,68,6]}])
def test_invalid_thresholds_fail_closed(bad):
    with pytest.raises(ValueError): Thresholds.model_validate(bad)


@pytest.mark.parametrize('pack,patch,question',[('worldcover','0','What is the land cover?'),
                            ('sen1floods11-hand-v1','India_900498','Map flood water')])
def test_real_cpu_end_to_end(tmp_path,monkeypatch,pack,patch,question):
    config=AskConfig(data_dir=tmp_path/'data',trace_dir=tmp_path/'trace')
    directory=config.worldcover_dir if pack=='worldcover' else config.flood_dir
    if not (directory/'MANIFEST.json').is_file(): pytest.skip(f'{pack} data absent: {directory}')
    if pack=='worldcover' and not (Path.home()/'ben-work/transfer-run-1/ben-landcover-s1s2-checkpoint.pt').is_file():
        pytest.skip('BEN s1s2 checkpoint absent')
    runtime=AskService(config)
    monkeypatch.setattr(app.state,'ask_service',runtime,raising=False)
    try:
        with TestClient(app) as client:
            response=ask(client,{'pack_id':pack,'patch_id':patch},question)
            assert response.status_code==200,response.text
            a=response.json()
            assert a['status']=='low_confidence' and a['confidence'] is None,a
            assert a['primary']['tool']==('landcover' if pack=='worldcover' else 'flood-otsu')
            assert client.get('/trace/'+a['trace_id']).json()['verified']
    finally: runtime.close()


def test_real_mumbai_s2_cloud_metadata_refuses_without_inference(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / 'tests/fixtures/mumbai-s2-cloudy-v2.tif'
    runtime = AskService(AskConfig(data_dir=tmp_path/'data', trace_dir=tmp_path/'trace'))
    monkeypatch.setattr(app.state, 'ask_service', runtime, raising=False)
    with TestClient(app) as client:
        uploaded = client.post('/scenes', files={'file': (fixture.name, fixture.read_bytes(), 'image/tiff')})
        assert uploaded.status_code == 201, uploaded.text
        data = uploaded.json()
        assert data['scene']['sensor'] == 'S2' and data['scene']['cloud_pct'] == 99.980801
        response = ask(client, data['upload_id'], 'What is the land cover?')
        assert response.status_code == 200, response.text
        answer = response.json()
        assert answer['status'] == 'refused' and answer['refusal_reason'] == 'cloud'
        assert answer['primary'] is None and any(e['needs_sensor'] == ['S1'] for e in answer['evidence'])
        chain = client.get('/trace/' + answer['trace_id']).json()
        assert chain['verified'] and not any(e['phase'] == 'execution' for e in chain['events'])


def test_error_after_timeout_is_audited_without_late_answer(api):
    client,runtime,tool=api
    runtime.config=replace(runtime.config,timeout=0.03)
    def slow_error(*args):
        time.sleep(0.08)
        raise ArithmeticError('private traceback contents')
    tool.run=slow_error
    a=ask(client,upload(client)).json()
    assert a['refusal_reason']=='timeout'
    time.sleep(0.1)
    events=client.get('/trace/'+a['trace_id']).json()['events']
    assert any(e.get('error_type')=='ArithmeticError' for e in events)
    assert not any(e.get('status')=='answered' for e in events)
    assert 'private' not in json.dumps(events)


def test_validity_mask_affects_scene_identity_and_preserves_band(api):
    client,runtime,_=api
    arrays=[]
    for col in (0,1):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=2,height=2,count=3,dtype='float32',crs='EPSG:32643',
                             transform=from_origin(500000,2400000,10,10)) as dst:
                data=np.full((3,2,2),-20,dtype=np.float32);data[2]=1;data[2,0,col]=0
                dst.write(data)
                for i,name in enumerate(('VV','VH','dataMask'),1):
                    dst.set_band_description(i,name);dst.update_tags(i,units='dB')
            arrays.append(runtime.scenes.raster(memory.read()).scene)
    assert arrays[0].nodata_pct==arrays[1].nodata_pct==25
    assert arrays[0].bands==('VV','VH','dataMask')
    assert arrays[0].scene_id!=arrays[1].scene_id


def test_actual_nodata_gate_with_partial_upload(api):
    client,runtime,tool=api
    runtime.thresholds=Thresholds(nodata_pct=10)
    ref=upload(client)
    original=runtime.scenes.load
    def load(reference):
        item=original(reference)
        item.scene=item.scene.model_copy(update={'nodata_pct':20})
        return item
    runtime.scenes.load=load
    a=ask(client,ref).json()
    assert a['refusal_reason']=='nodata' and tool.calls==0


def test_fresh_outside_india_refuses_before_stac(api, monkeypatch):
    client, _, tool = api
    monkeypatch.setenv('SATQUERY_OFFLINE', '0')

    def unexpected_fetch(*args):
        pytest.fail('An outside-India point must never reach STAC')

    monkeypatch.setattr('backend.routes.ask.fetch_chip', unexpected_fetch)
    response = client.post('/scenes/fetch', json={'lat': 48.45, 'lon': 16.15, 'start_date': '2025-08-29'})
    assert response.status_code == 200
    refusal = response.json()['refusal']
    assert refusal['refusal_reason'] == 'not_answerable'
    history = client.get('/trace/' + refusal['trace_id']).json()
    assert history['verified']
    assert any(event.get('policy') == 'out_of_region' for event in history['events'])
    assert tool.calls == 0


@pytest.mark.parametrize('offline_mode', [True, False])
def test_fresh_fallback_has_provenance_and_uses_the_same_gate(api, monkeypatch, offline_mode):
    from backend.fresh_scenes import ProviderError

    client, _, tool = api
    monkeypatch.setenv('SATQUERY_OFFLINE', '1' if offline_mode else '0')

    def failed_fetch(*args, **kwargs):
        assert not offline_mode, 'Offline mode must not call STAC'
        raise ProviderError('Earth Search unavailable.')

    monkeypatch.setattr('backend.routes.ask.fetch_chip', failed_fetch)
    response = client.post('/scenes/fetch', json={'lat': 19.025, 'lon': 72.835, 'start_date': '2025-08-29'})
    assert response.status_code == 200
    scene = response.json()
    assert scene['backup_place'] == 'Mumbai'
    assert scene['provenance']['mode'] == 'cached'
    assert scene['provenance']['label'] == 'Cached scene (offline)'
    assert scene['provenance']['cloud_pct_label'] == 'scene-level cloud cover'
    assert scene['fallback_reason'] == ('Offline mode is enabled.' if offline_mode else 'Earth Search unavailable.')
    assert scene['image'].startswith('data:image/png;base64,')
    answer = ask(client, scene['scene_ref'], question='What is the land cover?').json()
    assert answer['refusal_reason'] == 'cloud'
    assert tool.calls == 0


@pytest.mark.parametrize("place,slow,status", [
    ("Ludhiana", True, 200), ("Pune", True, 504), ("Ludhiana", False, 200),
])
def test_live_fetch_deadline(api, monkeypatch, place, slow, status):
    from threading import Event
    from backend.fresh_scenes import BACKUPS

    client, runtime, _ = api
    monkeypatch.setenv("SATQUERY_OFFLINE", "0")
    runtime.config = replace(runtime.config, live_fetch_timeout=0.05 if slow else 2)
    monkeypatch.setattr("backend.routes.ask.resolve_point", lambda *_: ((75.86, 30.9), None))
    release = Event()
    data = (BACKUPS / "ludhiana-s2-v2.tif").read_bytes()

    def fetch(*args, **kwargs):
        if slow:
            assert release.wait(3), "The response must arrive without waiting for the live read"
        return data

    monkeypatch.setattr("backend.routes.ask.fetch_chip", fetch)
    try:
        response = client.post("/scenes/fetch", json={"place": place, "start_date": "2026-10-28"})
    finally:
        release.set()
    assert response.status_code == status
    result = response.json()
    if status == 504:
        assert result["detail"] == "Live fetch timed out after 0.05s. No cached scene is available for this location."
    else:
        assert result["provenance"]["mode"] == ("cached" if slow else "live")
        assert result["fallback_reason"] == (
            "Live fetch timed out after 0.05s — showing cached scene from 2026-10-28" if slow else None)
    assert (runtime.config.data_dir / "fresh").exists() is not slow


def test_fresh_backup_manifest_matches_every_chip(api):
    from backend.fresh_scenes import BACKUPS
    from rasterio.warp import transform_bounds

    _, runtime, _ = api
    records = json.loads((BACKUPS / 'manifest.json').read_text())
    assert len({record['id'] for record in records}) == 5
    assert {record['sensor'] for record in records} == {'S1', 'S2'}
    for record in records:
        scene = runtime.scenes.load(PackRef(pack_id='fresh-backups', patch_id=record['id']))
        assert scene.provenance['item_id'] == record['item_id']
        assert scene.scene.sensor == record['sensor']
        assert scene.scene.acquired.isoformat() == record['date']
        assert transform_bounds(scene.scene.crs, 'EPSG:4326', *scene.scene.bounds) == pytest.approx(record['bbox'])
        assert scene.preview_image().size == (120, 120)


@pytest.mark.parametrize("question", [
    "Is water visible in the scene?",
    "Compare cropland and built-up areas in the image",
    "Which covers more of the image, cropland versus forest?",
    "Is this rural or urban?",
    "What is visible?",
])
def test_mlx_vqa_routes_visual_questions(api, question):
    from unittest.mock import Mock

    from core.tools.vqa_b13_mlx import ADAPTER_SHA, LABEL, MODEL_REV, B13MLXTool

    client, service, _ = api
    worker = Mock(ready=True)
    worker.ask.return_value = "yes"
    tool = service.registry.register(B13MLXTool(worker))
    service.locks[tool.name] = threading.Lock()
    scene = {"pack_id": "fresh-backups", "patch_id": "ludhiana-s2"}
    answer = ask(client, scene, question).json()
    assert answer["status"] == "low_confidence"
    assert answer["primary"]["value"] == {"answer": "yes", "label": LABEL}
    assert answer["primary"]["checkpoint_sha"] == ADAPTER_SHA
    worker.ask.assert_called_once()
    events = client.get(f"/trace/{answer['trace_id']}").json()["events"]
    event = next(e for e in events if e.get("runtime") == "8-bit MLX")
    assert event["model_revision"] == MODEL_REV
    assert event["adapter_sha256"] == ADAPTER_SHA
    assert event["latency_ms"] >= 0
    # B13 labelling is unchanged by the base-Qwen domain label: same evidence keys, no domain, no domain trace event.
    assert [set(e["summary"]) for e in answer["primary"]["evidence"]] == [{"label", "model_revision", "adapter_sha256", "runtime"}]
    assert not any("domain" in e["summary"] for e in answer["evidence"])
    assert not any(e.get("outcome") == "domain" for e in events)


def test_base_qwen_vqa_is_labelled_unverified_in_answer_and_trace(api, monkeypatch):
    from unittest.mock import Mock

    from core.tools.qwen_vl import QwenVLTool

    client, service, _ = api
    model = Mock()
    model.infer.return_value = {"answer": "1"}
    monkeypatch.setattr("orchestrator.registry.get", lambda name: model)
    tool = service.registry.register(QwenVLTool())
    service.locks[tool.name] = threading.Lock()
    answer = ask(client, {"pack_id": "fresh-backups", "patch_id": "ludhiana-s2"}, "Are there boats visible in the image?").json()
    label = {"type": "vqa", "domain": "outside tested domain, unverified", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
             "reason": "base model; gated VQA model (B13) not loaded in this profile"}
    assert answer["primary"]["tool"] == "qwen2.5vl-3b" and answer["primary"]["value"] == {"answer": "Yes, 1"}
    assert [e["summary"] for e in answer["primary"]["evidence"]] == [label]
    # The UI badges the first answer evidence with a string domain (AskWorkspace.tsx).
    assert next(e["summary"]["domain"] for e in answer["evidence"] if isinstance(e["summary"].get("domain"), str)) == label["domain"]
    events = client.get(f"/trace/{answer['trace_id']}").json()["events"]
    event = next(e for e in events if e.get("outcome") == "domain")
    assert {k: event[k] for k in label} == label and event["tool"] == "qwen2.5vl-3b"


def test_mlx_vqa_leaves_counts_to_counting_provider_and_reports_unavailable_worker(api, monkeypatch):
    from unittest.mock import Mock

    from core.tools.vqa_b13_mlx import B13MLXTool, UNAVAILABLE

    client, service, _ = api
    worker = Mock(ready=False)
    tool = service.registry.register(B13MLXTool(worker))
    scene = {"pack_id": "fresh-backups", "patch_id": "ludhiana-s2"}
    from core.tools.counting import CountingTool
    from models.base import ModelReadiness
    from models.counting import CUDA_REQUIRED, CountingModel

    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(False, "CUDA_UNAVAILABLE", CUDA_REQUIRED))
    service.registry.register(CountingTool())
    count = ask(client, upload_photo(client), "How many ships are there?").json()
    assert (count["status"], count["text"], count["primary"]) == ("refused", CUDA_REQUIRED, None)
    assert any(item["summary"].get("tool") == CountingModel.name for item in count["evidence"])
    missing = ask(client, scene, "Is there water?").json()
    assert (missing["refusal_reason"], missing["text"]) == ("tool_missing", UNAVAILABLE)
    capability = next(c for c in client.get("/capabilities").json()["capabilities"] if c["tool"] == tool.name)
    assert not capability["available"] and capability["reason"] == UNAVAILABLE
    worker.ask.assert_not_called()


@pytest.mark.parametrize("count", [0, None])
def test_ask_counts_with_adapter_and_refuses_malformed(api, monkeypatch, count):
    from threading import Lock
    from unittest.mock import Mock

    from core.counting import COUNT_MALFORMED
    from core.tools.counting import CountingTool
    from models.base import ModelReadiness
    from models.counting import CountingModel

    client, service, _ = api
    tool = service.registry.register(CountingTool())
    service.locks[tool.name] = Lock()
    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(True))
    output = {"answer": COUNT_MALFORMED, "evidence": [{"outcome": "malformed"}]}
    if count is not None:
        output = {"answer": "0 (ship)", "count": count, "evidence": [{"outcome": "counted"}]}
    infer = Mock(return_value=output)
    monkeypatch.setattr(CountingModel, "infer", infer)
    question = "How many ships are there?"
    result = ask(client, upload_photo(client), question).json()
    assert infer.call_args.args[1] == question
    if count is None:
        assert (result["status"], result["text"], result["primary"]) == ("refused", COUNT_MALFORMED, None)
    else:
        assert result["primary"]["tool"] == tool.name
        assert result["primary"]["value"]["count"] == count


@pytest.mark.parametrize("mode, modality, question, expected", [
    ("RGB", "aerial", "How many ships?", "validated domain"),
    ("RGB", "unknown", "How many ships?", "outside tested domain, unverified"),
    ("L", "aerial", "How many ships?", "outside tested domain, unverified"),
    ("RGB", "aerial", "How many trees?", "outside tested domain, unverified"),
    ("RGB", "sar", "How many ships?", None),
    ("RGBA", "aerial", "How many ships?", None),
])
def test_uploaded_image_domain_rules_and_radar_refusal(api, monkeypatch, mode, modality, question, expected):
    from threading import Lock
    from unittest.mock import Mock

    from core.adapter_domain import INPUT_REFUSAL
    from core.tools.counting import CountingTool
    from models import mac_adapters
    from models.base import ModelReadiness
    from models.counting import CountingModel

    client, service, _ = api
    tool = service.registry.register(CountingTool())
    service.locks[tool.name] = Lock()
    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(True))
    prediction = Mock(return_value="2")
    monkeypatch.setattr(mac_adapters.SHARED_MPS, "predict", prediction)
    monkeypatch.setattr(CountingModel, "_predict_cuda", prediction)
    scene = upload_photo(client, mode=mode, modality=modality)
    body = ask(client, scene, question).json()
    if expected is None:
        assert body["text"] == INPUT_REFUSAL and body["primary"] is None
        prediction.assert_not_called()
    else:
        assert body["primary"]["value"]["count"] == 2
        assert any(item["summary"].get("domain") == expected for item in body["evidence"])
        prediction.assert_called_once()


def test_mac_grounding_routes_to_sealed_adapter_and_refuses_sar(api, monkeypatch):
    from threading import Lock
    from unittest.mock import Mock

    from core.adapter_domain import INPUT_REFUSAL
    from core.tools.grounding_adapter import GroundingAdapterTool
    from models import grounding_adapter
    from models.base import ModelReadiness

    client, service, _ = api
    monkeypatch.setenv("SATQUERY_MAC_ADAPTERS", "1")
    tool = service.registry.register(GroundingAdapterTool())
    service.locks[tool.name] = Lock()
    monkeypatch.setattr(grounding_adapter.GroundingAdapter, "readiness", lambda _: ModelReadiness(True))
    monkeypatch.setattr(grounding_adapter, "tested_expression", lambda expression: expression == "the ship")
    prediction = Mock(return_value="[10,20,300,400]")
    monkeypatch.setattr(grounding_adapter.SHARED_MPS, "predict", prediction)
    question = "Locate the ship."  # The registered template receives the expression.
    result = ask(client, upload_photo(client, modality="aerial", image_format="JPEG"), question).json()
    assert result["primary"]["tool"] == tool.name
    assert prediction.call_args.args[:1] == ("grounding",)
    assert prediction.call_args.args[3] == 64
    assert prediction.call_args.args[2].startswith("Locate the object described by: the ship.")
    assert any(item["summary"].get("domain") == "validated domain" for item in result["evidence"])
    box = next(item for item in result["evidence"] if item["kind"] == "boxes")
    assert box["summary"]["boxes"][0]["coordinates"] == [.01, .02, .3, .4]
    radar = ask(client, upload_photo(client, modality="sar"), question).json()
    assert radar["text"] == INPUT_REFUSAL and radar["primary"] is None
    prediction.assert_called_once()


def test_counting_abstention_is_refused_with_traced_reason_and_no_probability(api, monkeypatch):
    from threading import Lock
    from unittest.mock import Mock

    from core import count_confidence as cc
    from core.tools.counting import CountingTool
    from models.base import ModelReadiness
    from models.counting import CountingModel

    client, service, _ = api
    tool = service.registry.register(CountingTool())
    service.locks[tool.name] = Lock()
    monkeypatch.setattr(CountingModel, "readiness", lambda _: ModelReadiness(True))
    abstention = {"outcome": "abstained", "reason": "below_threshold", "raw_score_uncalibrated": 0.21, "gate": cc.GATE,
                  "gate_commit": cc.GATE_COMMIT, "selection_commit": cc.SELECTION_COMMIT, "selection_sha256": cc.SELECTION_SHA256}
    monkeypatch.setattr(CountingModel, "infer", Mock(return_value={
        "answer": cc.LOW_CONFIDENCE, "evidence": [{"outcome": "abstained", "abstention": abstention}]}))
    result = ask(client, upload_photo(client), "How many ships are there?").json()
    assert (result["status"], result["text"], result["primary"], result["confidence"], result["refusal_reason"]) == (
        "abstained_low_confidence", "Low confidence: count not given.", None, None, None)
    events = client.get("/trace/" + result["trace_id"]).json()["events"]
    event = next(e for e in events if e.get("outcome") == "abstained")
    assert event["reason"] == "below_threshold" and event["gate_commit"] == "65e6644"
    assert event["raw_score_uncalibrated"] == 0.21 and event["checkpoint_sha"]
    assert not any("calibrated_probability" in json.dumps(e) for e in events)
    assert any(e.get("status") == "abstained_low_confidence" for e in events)


def fake_plain(monkeypatch,reply='999 synthetic plain reply'):
    calls=[]
    from models import mac_adapters
    monkeypatch.setattr('backend.ask_service.shared_mps_enabled',lambda:True)
    monkeypatch.setattr(mac_adapters.SHARED_MPS,'predict',
                        lambda task,images,prompt,max_tokens,**kw:calls.append((task,prompt,max_tokens,len(images))) or reply)
    return calls


def without_trace_id(answer):
    return {k:v for k,v in answer.items() if k!='trace_id'}


def plain_events(runtime,answer):
    return [e for e in runtime.verified_trace(answer['trace_id'])['events'] if e['phase']=='compare_plain']


def test_compare_flag_off_is_unchanged(api,monkeypatch):
    client,runtime,tool=api
    monkeypatch.delenv('SATQUERY_COMPARE',raising=False)
    calls=fake_plain(monkeypatch)
    ref=upload(client)
    plain=ask(client,ref).json()
    asked=client.post('/ask?compare=1',json={'question':'Map flood water','scene_ref':ref}).json()
    assert without_trace_id(asked)==without_trace_id(plain) and 'compare_plain' not in asked
    assert plain_events(runtime,asked)==[] and calls==[]
    assert 'compare' not in client.get('/health').json()


def test_compare_on_but_not_requested_adds_nothing(api,monkeypatch):
    client,runtime,tool=api
    monkeypatch.setenv('SATQUERY_COMPARE','1')
    calls=fake_plain(monkeypatch)
    a=ask(client,upload(client)).json()
    assert 'compare_plain' not in a and plain_events(runtime,a)==[] and calls==[]
    assert client.get('/health').json()['compare'] is True


def test_compare_on_returns_display_only_plain_answer_and_traces_it(api,monkeypatch):
    client,runtime,tool=api
    monkeypatch.setenv('SATQUERY_COMPARE','1')
    calls=fake_plain(monkeypatch)
    ref=upload(client)
    before=ask(client,ref).json()
    asked=client.post('/ask?compare=1',json={'question':'Map flood water','scene_ref':ref}).json()
    after=ask(client,ref).json()
    plain=asked.pop('compare_plain')
    assert plain=={'outcome':'answered','text':'999 synthetic plain reply'}
    # SatQuery's answer is the same with and without the comparison, and on the next request
    assert without_trace_id(asked)==without_trace_id(before)==without_trace_id(after)
    assert '999' not in json.dumps(asked) and '999' not in json.dumps(after)  # never primary or evidence
    assert calls==[(None,'Map flood water',50,1)]  # adapters off, question verbatim, VQA token limit
    [event]=plain_events(runtime,{'trace_id':asked['trace_id']})
    assert {k:event[k] for k in ('model_id','adapters','prompt','max_new_tokens','outcome','text')}=={
        'model_id':'Qwen/Qwen2.5-VL-3B-Instruct','adapters':'disabled','prompt':'question verbatim',
        'max_new_tokens':50,'outcome':'answered','text':'999 synthetic plain reply'}
    assert not {'tool','checkpoint_sha','adapter_sha256','domain','warning','rule','status','type'}&event.keys()
    assert plain_events(runtime,after)==[] and runtime.verified_trace()['verified']


def test_compare_failure_is_reported_not_raised(api,monkeypatch):
    client,runtime,tool=api
    monkeypatch.setenv('SATQUERY_COMPARE','1')
    monkeypatch.setattr('backend.ask_service.shared_mps_enabled',lambda:False)
    ref=upload(client)
    asked=client.post('/ask?compare=1',json={'question':'Map flood water','scene_ref':ref}).json()
    assert asked.pop('compare_plain')=={'outcome':'not_run',
        'reason':'The plain comparison needs the shared Mac model (SATQUERY_MAC_ADAPTERS=1).'}
    assert without_trace_id(asked)==without_trace_id(ask(client,ref).json())
    assert plain_events(runtime,asked)[0]['outcome']=='not_run' and runtime.verified_trace()['verified']


def test_compare_runs_the_plain_model_when_satquery_refuses(api,monkeypatch):
    client,runtime,tool=api
    monkeypatch.setenv('SATQUERY_COMPARE','1')
    calls=fake_plain(monkeypatch)
    def gate(query,scene,choice,registry,**kwargs):
        return GateDecision(None,'S1','not_answerable',(Evidence(kind='text',summary={'rule':'not_answerable'}),))
    monkeypatch.setattr('core.answer.evaluate',gate)
    asked=client.post('/ask?compare=1',json={'question':'Map flood water','scene_ref':upload(client)}).json()
    assert asked['status']=='refused' and asked['primary'] is None and tool.calls==0
    assert asked['compare_plain']=={'outcome':'answered','text':'999 synthetic plain reply'} and len(calls)==1
    assert runtime.verified_trace()['verified']
