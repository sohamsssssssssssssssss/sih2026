"""Single-process T09 runtime: shared lazy tools, per-tool locks and deadlines."""
import asyncio
import hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import resource
import subprocess
import threading
import time
from uuid import uuid4

from backend.ask_scenes import SceneStore
from backend.config import AskConfig, ROOT
from core import change_guard
from core.answer import assemble, decide, record_events
from core.gate import GateDecision, OUTSIDE_INDIA, Thresholds
from core import registry as registry_module
from core.router import VQA_MLX
from core.schema import Answer, Evidence, Query, ToolResult
from core.tools.change_v2 import enabled as change_v2_enabled
from core.tools.vqa_b13_mlx import B13MLXTool, enabled
from orchestrator import trace
from models import mac_adapters
from models.mac_adapters import enabled as shared_mps_enabled
from models.qwen_vl.model import MAX_NEW_TOKENS as PLAIN_MAX_TOKENS, QwenVLModel

logger=logging.getLogger('uvicorn.error')
COMPARE_ENV='SATQUERY_COMPARE'


def compare_enabled():
    return os.environ.get(COMPARE_ENV)=='1'


def memory():
    # macOS ru_maxrss is bytes; Linux reports KiB.
    import sys
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'peak_rss_bytes':int(peak if sys.platform=='darwin' else peak*1024)}


class RequestState:
    def __init__(self,timeout,source=None):
        self.trace_id=uuid4().hex
        self.source=source
        self.deadline=time.monotonic()+timeout
        self.lock=threading.Lock()
        self.closed=False

    def expired(self):
        return self.closed or time.monotonic()>=self.deadline


class AskService:
    def __init__(self,config=None,registry=None):
        self.config=config or AskConfig()
        thresholds_payload=self.config.thresholds_file.read_bytes()
        self.thresholds=Thresholds.model_validate_json(thresholds_payload)
        self.thresholds_sha=hashlib.sha256(thresholds_payload).hexdigest()
        self.scenes=SceneStore(self.config)
        self.config.trace_dir.mkdir(parents=True,exist_ok=True)
        trace.TRACE_PATH=self.config.trace_dir/'trace.jsonl'
        self.registry=registry
        self.vqa = None
        if self.registry is None:
            registry_module.register_default_tools()
            self.registry=registry_module._DEFAULT
            if enabled() and not shared_mps_enabled():
                self.registry = registry_module.ToolRegistry()
                for tool in registry_module.list_tools():
                    self.registry.register(tool)
                self.vqa = self.registry.register(B13MLXTool())
        for tool in self.registry.list():
            if tool.name=='landcover': tool.cloud_threshold=self.thresholds.cloud_pct
        self.locks={t.name:threading.Lock() for t in self.registry.list()}
        self.loaded={}
        if self.vqa is not None:
            try:
                self.vqa.worker.start()
                self.loaded[VQA_MLX] = ['ready']
            except (OSError, ValueError, RuntimeError) as error:
                logger.warning('Mac VQA startup failed: %s', error)
        self.upload_lock=asyncio.Lock()
        self.executor=ThreadPoolExecutor(max_workers=4,thread_name_prefix='ask')
        try:
            self.commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError): self.commit='unknown'

    def close(self):
        self.executor.shutdown(wait=False,cancel_futures=True)
        if self.vqa is not None:
            with self.locks[VQA_MLX]:
                self.vqa.worker.close()

    def verified_trace(self,trace_id=None):
        with trace._LOCK:
            chain=trace.records()
            verified,message=trace.verify_chain()  # re-reads disk, not only the cached chain
            events=[r for r in chain if trace_id is None or r.get('trace_id')==trace_id]
        return {'events':events,'verified':verified,'message':message,'chain_scope':'entire persisted chain'}

    def outside_region(self):
        checked = self.verified_trace()
        if not checked['verified']:
            raise trace.TraceIntegrityError(checked['message'])
        trace_id = uuid4().hex
        summary = {'rule': 'region', 'outcome': 'out_of_region', 'policy': 'out_of_region',
                   'threshold': list(self.thresholds.india_bounds), 'detail': OUTSIDE_INDIA}
        record_events(trace_id, 'gate', [summary])
        gate = GateDecision(None, 'UNKNOWN', 'not_answerable', (Evidence(kind='text', summary=summary),))
        return assemble(None, gate, None, trace_id=trace_id)

    def work(self,request,state):
        first=self.scenes.load(request.scene_ref)
        second=self.scenes.load(request.second_scene_ref) if request.second_scene_ref is not None and change_v2_enabled() else None
        query=Query(text=request.question,qtype='change' if request.second_scene_ref is not None else 'open')
        with state.lock:
            if state.expired(): return None
            checked=self.verified_trace()
            if not checked['verified']: raise trace.TraceIntegrityError(checked['message'])
            record_events(state.trace_id,'config',[{'thresholds_sha256':self.thresholds_sha,
                          'thresholds':self.thresholds.model_dump(mode='json'),'timeout_s':self.config.timeout,
                          **({'source':state.source} if state.source else {})}])
            record_events(state.trace_id,'scene',[{'scene_id':first.scene.scene_id,'source':first.scene.source,
                                                  **(first.provenance or {})}])
            if second: record_events(state.trace_id,'scene',[{'scene_id':second.scene.scene_id,'source':second.scene.source,
                                                              **(second.provenance or {})}])
            _,gate=decide(query,first.scene,self.registry,trace_id=state.trace_id,
                          band_means=(first.means(),),
                          thresholds=self.thresholds,**({'second_scene':second.scene} if second else {}))
            if not gate.passed:
                answer=assemble(None,gate,None,trace_id=state.trace_id)
                state.closed=True
                return answer
        tool=self.registry.get(gate.tool)
        lock=self.locks[tool.name]
        if not lock.acquire(timeout=max(0,state.deadline-time.monotonic())): return None
        try:
            if state.expired(): return None
            before=set(getattr(tool,'_loaded',{}))
            try:
                if tool.name in ('landcover','fusion_landcover') and hasattr(tool,'_load'):
                    # Metadata gate passed; load under the tool lock before checking
                    # distribution shift against the checkpoint's own TRAIN statistics.
                    _,stats,_,_=tool._load(gate.mode.lower())
                    train={};means={}
                    for key,stat in stats.items():
                        values=first.arrays[key]['pixels'].astype(np.float32)
                        values=(np.clip(values,np.array(stat['clip_lo'])[:,None,None],np.array(stat['clip_hi'])[:,None,None])
                                if key=='s1' else values*stat['scale'])
                        for band,mean,std,observed in zip(first.arrays[key]['bands'],stat['mean'],stat['std'],values):
                            train[band]=(mean,std)
                            if np.isfinite(observed).any(): means[band]=float(observed[np.isfinite(observed)].mean())
                    after_load=set(getattr(tool,'_loaded',{}))
                    if after_load-before:
                        self.loaded[tool.name]=sorted(after_load)
                        logger.info('tool_load tool=%s modes=%s memory=%s',tool.name,self.loaded[tool.name],memory())
                    with state.lock:
                        if state.expired(): return None
                        if after_load-before:
                            record_events(state.trace_id,'load',[{'tool':tool.name,'modes':sorted(after_load-before),**memory()}])
                        _,gate=decide(query,first.scene,self.registry,trace_id=state.trace_id,
                                      band_means=(means,),
                                      training_stats=train,thresholds=self.thresholds)
                        if not gate.passed:
                            state.closed=True
                            return assemble(None,gate,None,trace_id=state.trace_id)
                    before=after_load
                if tool.name=='change_v2':
                    verdict=change_guard.check(first.arrays['s2']['pixels'],second.arrays['s2']['pixels'],first.provenance,second.provenance)
                    with state.lock:
                        record_events(state.trace_id,'gate',[{'rule':'radiometric_guard','outcome':'refused' if verdict['rule'] else 'pass',
                                      'fired':verdict['rule'],'key':verdict['key'],'median_diff_dn':verdict['median_diff_dn'],
                                      'max_median_diff_dn':change_guard.MAX_MEDIAN_DIFF_DN}])
                        if verdict['rule']:
                            refusal=Evidence(kind='text',summary={'rule':'radiometric_guard','outcome':'refused','policy':'adapter',
                                             'detail':verdict['text'],'fired':verdict['rule'],'median_diff_dn':verdict['median_diff_dn']})
                            state.closed=True
                            return assemble(None,GateDecision(gate.tool,gate.mode,'not_answerable',(*gate.evidence,refusal)),None,trace_id=state.trace_id)
                pixels=({'t1':first.arrays['s2'],'t2':second.arrays['s2'],'scene2_id':second.scene.scene_id}
                        if tool.name=='change_v2' else first.pixels(tool.name,gate.mode,self.config.data_dir/'previews'))
                with state.lock:
                    if state.expired(): return None
                    record_events(state.trace_id,'execution',[{'tool':tool.name,'mode':gate.mode,'outcome':'start'}])
                result=tool.run(first.scene,query,pixels)
            except Exception as error:
                result=ToolResult(tool=tool.name,tool_version=tool.version,latency_ms=0,
                                  value={'error':'Tool execution failed','error_type':type(error).__name__})
            after=set(getattr(tool,'_loaded',{}))
            if after-before or (tool.name not in self.loaded and isinstance(result,ToolResult)
                                 and not (isinstance(result.value,dict) and 'error' in result.value)):
                self.loaded[tool.name]=sorted(after) or ['ready']
                logger.info('tool_load tool=%s modes=%s memory=%s',tool.name,self.loaded[tool.name],memory())
            with state.lock:
                if state.expired():
                    if isinstance(result,ToolResult) and isinstance(result.value,dict) and 'error' in result.value:
                        record_events(state.trace_id,'execution',[{'outcome':'error_after_timeout','tool':tool.name,
                                      'error_type':result.value.get('error_type','ToolError')}])
                    return None  # timed-out native work retains the tool lock and cannot publish an answer
                if after-before:
                    record_events(state.trace_id,'load',[{'tool':tool.name,'modes':sorted(after-before),**memory()}])
                if tool.name == VQA_MLX:
                    if tool.unavailable_reason:
                        self.loaded.pop(VQA_MLX, None)
                        unavailable = Evidence(kind='text', summary={'rule': 'tool_available',
                            'outcome': 'refused', 'policy': 'vqa_unavailable', 'detail': tool.unavailable_reason})
                        record_events(state.trace_id, 'execution', [unavailable.summary])
                        gate = GateDecision(tool.name, gate.mode, 'tool_missing', (*gate.evidence, unavailable))
                    else:
                        record_events(state.trace_id, 'execution', [
                            {'tool': tool.name, **e.summary, 'latency_ms': result.latency_ms}
                            for e in result.evidence
                        ])
                answer=assemble(result,gate,tool.status,trace_id=state.trace_id)
                state.closed=True
                return answer
        finally:
            lock.release()

    def plain(self,request,state):
        """Display-only: the same question and image on the resident base model with adapters disabled.
        It never feeds the gate, router, abstention or SatQuery's answer."""
        started=time.monotonic()
        try:
            if not shared_mps_enabled():
                raise RuntimeError('The plain comparison needs the shared Mac model (SATQUERY_MAC_ADAPTERS=1).')
            image=self.scenes.load(request.scene_ref).preview_image()
            # task=None runs SHARED_MPS under model.disable_adapter(): no second model load
            reply=mac_adapters.SHARED_MPS.predict(None,[image],request.question,PLAIN_MAX_TOKENS,clean_up=False)
            result={'outcome':'answered','text':reply}
        except Exception as error:
            result={'outcome':'not_run','reason':str(error) or type(error).__name__}
        with state.lock:
            if state.expired(): return None
            state.closed=True
            # Keys deliberately avoid tool/checkpoint_sha/domain/status, which the answer's own readers use.
            record_events(state.trace_id,'compare_plain',[{'model_id':QwenVLModel.version,'adapters':'disabled',
                          'prompt':'question verbatim','max_new_tokens':PLAIN_MAX_TOKENS,
                          'latency_ms':round((time.monotonic()-started)*1000),**result}])
            return result

    async def compare(self,request,answer):
        state=RequestState(self.config.timeout)
        state.trace_id=answer.trace_id
        if answer.refusal_reason=='timeout':
            result={'outcome':'not_run','reason':'SatQuery timed out, so the plain model was not run.'}
            record_events(state.trace_id,'compare_plain',[{'model_id':QwenVLModel.version,**result}])
            return result
        loop=asyncio.get_running_loop()
        future=loop.run_in_executor(self.executor,self.plain,request,state)  # after the answer: never in parallel
        done,_=await asyncio.wait({future},timeout=self.config.timeout)
        if done and (result:=future.result()) is not None: return result
        if not done: future.add_done_callback(lambda f:f.exception() if not f.cancelled() else None)
        with state.lock:
            state.closed=True
            result={'outcome':'not_run','reason':f'The plain model did not answer within {self.config.timeout:g} s.'}
            record_events(state.trace_id,'compare_plain',[{'model_id':QwenVLModel.version,**result}])
            return result

    async def ask(self,request,source=None):
        state=RequestState(self.config.timeout,source)
        loop=asyncio.get_running_loop()
        future=loop.run_in_executor(self.executor,self.work,request,state)
        done,_=await asyncio.wait({future},timeout=self.config.timeout)
        if done:
            answer=future.result()
            if answer is not None: return answer
        # Python cannot safely kill a running native inference thread. Retain its
        # lock until completion, suppress late answers, and keep the HTTP deadline.
        if not done:
            future.add_done_callback(lambda f:f.exception() if not f.cancelled() else None)
        with state.lock:
            state.closed=True
            record_events(state.trace_id,'execution',[{'outcome':'timeout','timeout_s':self.config.timeout}])
            return assemble(None,GateDecision(None,'UNKNOWN','timeout',()),None,trace_id=state.trace_id)
