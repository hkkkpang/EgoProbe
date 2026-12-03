"""User-turn continuation around the unchanged native agent tool loop."""
import copy
from .prompts import question_text, parse
from evaluation.adapters.base import AnswerResult


class Episode:
    def __init__(self, agent, ltm, stm):
        self.agent = agent
        self.ltm, self.stm = copy.deepcopy(ltm), copy.deepcopy(stm)
        self.images = agent._load_images_from_short_term_memory(self.stm)
        self.messages = None
        self.history = []
        self.metadata = {}

    def answer(self, question, options, history):
        expected = [{k:t[k] for k in ('question','options','raw_output')} for t in history]
        if expected != self.history: raise ValueError('Episode history mismatch')
        text = question_text(question,options)
        if self.messages is None:
            self.messages = [{'role':'system','content':self.agent._create_system_prompt()},
                {'role':'user','content':self.agent._build_user_message(text,self.ltm,self.stm)}]
        else:
            self.messages.append({'role':'user','content':text})
        manager = self.agent.tool_manager
        # Native loop initializes tools on entry. Across benchmark R1 -> R2 retain
        # search history while still using the native initializer and tool loop.
        initialize = manager.initialize
        searches = list(manager.search_history) if self.history else []
        def continuing_initialize(*args, **kwargs):
            initialize(*args, **kwargs)
            manager.search_history = list(searches)
        manager.initialize = continuing_initialize
        try:
            result = self.agent._run_inference_loop(self.messages,self.images,self.ltm,self.stm)
        finally:
            manager.initialize = initialize
        self.messages = result.messages
        # Parse full final response, not native's first-box extraction, so
        # contradictory or illegal final answers cannot silently become valid.
        raw = self.messages[-1]['content'] if self.messages and self.messages[-1]['role']=='assistant' else result.answer
        if not isinstance(raw,str): raise ValueError('Non-text final assistant response')
        self.history.append({'question':question,'options':copy.deepcopy(options),'raw_output':raw})
        self.metadata = {'native_answer':result.answer,'tool_calls':copy.deepcopy(result.tool_calls),
            'messages':copy.deepcopy(self.messages),'input_tokens':result.input_tokens,
            'output_tokens':result.output_tokens,'native_turns':result.num_turns,
            'history_mode':'native_transcript_with_tool_images','history_turns':len(history)}
        return AnswerResult(raw,parse(raw,options))
