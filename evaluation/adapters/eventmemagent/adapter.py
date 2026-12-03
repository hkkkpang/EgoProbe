"""Native prefix or incremental memory construction with isolated episodes."""
import copy
import importlib.metadata
import os
import random
from contextlib import contextmanager
from pathlib import Path
from . import native
from .episode import Episode
from .prefix_media import PrefixReader
from .prompts import parse


class EventMemAgentAdapter:
    supports_multi_turn = True
    supports_checkpoint = False

    @classmethod
    def video_input_requirements(cls, model, protocol): return {}
    @classmethod
    def additional_model_paths(cls, model): return {'embedding':model['embedding_checkpoint_path']}
    @classmethod
    def prompt_version(cls, fmt): return 'eventmemagent-native-prefix-mcq-v1-'+fmt

    def load(self, config):
        import requests
        from .progress import Progress
        self.progress = Progress()
        self.config = copy.deepcopy(config)
        v = config['eventmemagent']
        for key in ('caption_revision','ocr_revision','detection_revision'):
            if not isinstance(v[key],str) or not v[key].strip():
                raise ValueError(f'Set {key} to the deployed service checkpoint/revision; no invented defaults')
        # Check services before allocating the policy. Revisions are operator
        # declarations, not remotely attested weights; recorded as such.
        headers = {'Authorization':'Bearer '+os.environ.get('MEMORY_API_KEY','EMPTY')}
        r = requests.get(v['caption_api_base'].rstrip('/')+'/models',headers=headers,timeout=15)
        r.raise_for_status()
        if v['caption_model'] not in {x['id'] for x in r.json()['data']}:
            raise ValueError('Caption service model name mismatch')
        for key in ('ocr_api_url','detection_api_url'):
            r = requests.get(v[key].rsplit('/',1)[0]+'/health',timeout=15); r.raise_for_status()
            if r.json().get('status') != 'healthy': raise ValueError(f'Unhealthy {key}')
        module, Builder = native.load(config['upstream_path'])
        # Native constructor exposes these controls through environment only.
        # Scope overrides to construction and restore caller environment.
        overrides = {'EVAL_MAX_NUM_SEQS':str(v['max_num_seqs']),
                     'EVAL_MM_PROCESSOR_CACHE_GB':str(v['mm_processor_cache_gb'])}
        previous = {k:os.environ.get(k) for k in overrides}
        try:
            os.environ.update(overrides)
            self.agent = module.VideoAgent(model_path=config['checkpoint_path'],
                tool_config_path=str(Path(config['upstream_path'])/'configs/tools.yaml'),
                embedding_model_path=config['embedding_checkpoint_path'],
                max_assistant_turns=v['max_assistant_turns'],max_new_tokens=config['max_new_tokens'],
                temperature=v['temperature'],tensor_parallel_size=v['tensor_parallel_size'],
                gpu_memory_utilization=v['gpu_memory_utilization'],max_model_len=v['max_model_len'])
        finally:
            for k,value in previous.items():
                if value is None: os.environ.pop(k,None)
                else: os.environ[k] = value
        generate = self.agent._generate
        def checked_generate(*args, **kwargs):
            self.stop_check()
            return generate(*args, **kwargs)
        self.agent._generate = checked_generate
        tm = self.agent.tool_manager
        tm.ocr_api_url = v['ocr_api_url']; tm.detection_api_url = v['detection_api_url']
        native.install_ocr_client(tm, config['upstream_path'])
        tm._ensure_embedding_model()
        if tm.embedding_model is None: raise RuntimeError('Embedding model failed; keyword fallback forbidden')
        execute = tm.execute_tool
        async def checked_tool(name, arguments):
            response, images = await execute(name,arguments)
            # Preserve genuine no-results/invalid-agent-action responses, but do
            # not score infrastructure outages as model answers.
            if response.startswith(('OCR API error:', 'OCR error:', 'Detection API error:', 'Detection error:')):
                raise RuntimeError(response)
            return response, images
        tm.execute_tool = checked_tool
        self.builder = Builder(api_base=v['caption_api_base'],
            api_key=os.environ.get('MEMORY_API_KEY','EMPTY'),model_name=v['caption_model'],
            embedding_model_name=config['embedding_checkpoint_path'])
        # Preserve native construction embeddings (FP16/device_map=auto) and
        # query embeddings (CPU) rather than silently changing precision.
        self.builder._init_models()
        from .caption_inputs import install_caption_policy
        install_caption_policy(self.builder, v.get('caption_input_policy', 'native'), self.progress)
        if self.builder.embedding_model is None:
            raise RuntimeError('Native memory embedding model failed to load')
        extract = self.builder._extract_embedding
        def checked_embedding(text):
            value = extract(text)
            if value is None: raise RuntimeError('Event embedding generation failed')
            return value
        self.builder._extract_embedding = checked_embedding
        call = self.builder._call_vlm
        def checked_caption(*args, **kwargs):
            self.stop_check()
            self.builder._last_caption_http_error = None
            try:
                value = call(*args, **kwargs)
            except RuntimeError as exc:
                detail = self.builder._last_caption_http_error
                if detail:
                    raise RuntimeError(f'{exc}; {detail}') from exc
                raise
            if not value: raise RuntimeError('Empty caption output; placeholder memory forbidden')
            self.stop_check()
            return value
        self.builder._call_vlm = checked_caption
        self.builder._progress = self.progress
        for name, stage in (('_call_vlm', 'caption'), ('_extract_embedding', 'embedding'),
                            ('_create_event', 'event_construction')):
            setattr(self.builder, name, self.progress.wrap(getattr(self.builder, name), stage))
        self.agent._generate = self.progress.wrap(self.agent._generate, 'policy_generation')
        checked_execute = tm.execute_tool
        async def timed_tool(name, arguments):
            with self.progress.phase('tool', tool=name):
                return await checked_execute(name, arguments)
        tm.execute_tool = timed_tool
        self.progress.emit('adapter_load', 'end')
        self.release_prefix()

    def prepare_prefix(self, media, query, seed, stop_check=lambda:None):
        import numpy as np
        import torch
        self.release_prefix(); self.stop_check = stop_check
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.progress.context = {'query_time_sec':query, 'prefix_seed':seed}
        reader = PrefixReader(media,query,stop_check,progress=self.progress)
        self.builder._reader_factory = lambda *args,**kwargs: reader
        try:
            with self.progress.phase('memory_construction'):
                self.ltm, self.stm = self.builder.process_video('benchmark_visible_prefix')
            stop_check()
            if not self.stm: raise RuntimeError('Empty native short-term memory')
            self.audit = {**reader.audit(),'query_time_sec':query,'prefix_seed':seed,
                'caption_sampling':'native temperature=0.7; remote nondeterminism possible',
                'ltm_events':len(self.ltm),'stm_frames':len(self.stm),
                'memory_persisted':False,'construction':'shared_query_v1'}
            return self.audit
        finally:
            reader.close()
            self.builder._reader_factory = None

    @contextmanager
    def answer_context(self):
        if self.episode is not None or not self.stm: raise ValueError('Invalid episode')
        self.agent.tool_manager.initialize([],[],[])
        try:
            self.episode = Episode(self.agent,self.ltm,self.stm)
            yield
        finally:
            self.episode = None
            self.agent.tool_manager.initialize([],[],[])

    def answer_turn(self, question, options, history):
        if self.episode is None: raise ValueError('No isolated episode')
        return self.episode.answer(question,options,history)
    def answer(self, question, options): return self.answer_turn(question,options,[]).raw_output
    def parse_answer(self, raw, options): return parse(raw,options)
    def answer_metadata(self): return copy.deepcopy(self.episode.metadata)
    def memory_stats(self): return {'ltm_events':len(self.ltm),'stm_frames':len(self.stm)}
    def diagnostic_state(self):
        """Audit only: known memory contents and episode/tool cleanup, not model weights."""
        from evaluation.adapters.streaming_vlm.diagnostics import fingerprint
        def plain(value):
            if isinstance(value, dict): return {k:plain(v) for k,v in value.items()}
            if isinstance(value, (list,tuple)): return [plain(v) for v in value]
            if hasattr(value, 'tolist'): return value.tolist()
            return value
        manager = self.agent.tool_manager
        return {'memory':fingerprint(plain({'ltm':self.ltm,'stm':self.stm})),
                'memory_empty':not self.ltm and not self.stm,
                'episode_empty':self.episode is None,
                'tools_empty':all(not getattr(manager,k) for k in
                    ('long_term_memory','short_term_memory','short_term_memory_raw','search_history'))}
    def release_prefix(self):
        self.ltm,self.stm,self.audit,self.episode = [],[],None,None
        if hasattr(self,'agent'): self.agent.tool_manager.initialize([],[],[])
    def runtime_info(self):
        versions = {x:importlib.metadata.version(x) for x in
                    ('torch','transformers','vllm','decord','Pillow','numpy','sentence-transformers')}
        v = self.config['eventmemagent']
        construction = v['memory_construction']
        return {'adapter':'eventmemagent','protocol':('native_event_memory_stream' if construction == 'incremental_stream_v1' else 'native_event_memory_prefix'),
                'max_num_seqs':v['max_num_seqs'],'mm_processor_cache_gb':v['mm_processor_cache_gb'],
                'gpu_memory_utilization':v['gpu_memory_utilization'],
                'dependencies':versions,'resume':('stream_state_and_results' if construction == 'incremental_stream_v1' else 'results_only'),'memory_construction':construction,
                'service_revision_basis':'operator_declared',
                'services':{k:v[k] for k in ('caption_revision','ocr_revision','detection_revision')},
                'tool_top_k':self.agent.tool_manager.top_k,
                'tool_similarity_threshold':self.agent.tool_manager.similarity_threshold}
    def close(self):
        # Deleting the agent alone is insufficient: generate/tool wrappers hold
        # reference cycles, and vLLM owns worker processes outside Python GC.
        # Shut down only this adapter's policy engine, never global process
        # groups or external caption/OCR/detection services.
        agent = getattr(self, 'agent', None)
        try:
            self.release_prefix()
        finally:
            try:
                llm = getattr(agent, 'llm', None)
                if llm is not None:
                    native.shutdown_policy(llm)
                    agent.llm = None
            finally:
                if hasattr(self,'builder'): del self.builder
                if hasattr(self,'agent'): del self.agent
                if hasattr(self,'progress'): self.progress.close()
