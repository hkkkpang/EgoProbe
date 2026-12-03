"""Only observation content and current-turn question are exposed to models."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerResult:
    raw_output: str
    predicted_option_id: str | None


class StreamingAdapter(ABC):
    supports_multi_turn = False
    supports_checkpoint = False

    @classmethod
    def additional_model_paths(cls, model):
        """Optional auxiliary weights included in run identity; legacy default unchanged."""
        return {}

    @classmethod
    def video_input_requirements(cls, model, protocol):
        """Legacy adapters keep their existing protocol-driven input schedule."""
        return {'sample_fps': protocol['sample_fps'], 'chunk_frames': protocol['chunk_frames']}

    def save_checkpoint(self, directory):
        raise NotImplementedError('Adapter does not support checkpoint')

    def load_checkpoint(self, directory, metadata):
        raise NotImplementedError('Adapter does not support checkpoint')

    def parse_answer(self, raw_output, options):
        raise NotImplementedError('Adapter must normalize its own answer format')

    def answer_turn(self, question, options, history):
        """Return AnswerResult; history contains only actual earlier dialogue turns."""
        raise NotImplementedError('Adapter has no multi-turn support')

    @abstractmethod
    def load(self, config): ...

    @abstractmethod
    def reset(self): ...

    @abstractmethod
    def answer_context(self):
        """Context manager isolating ALL answer/tail changes, restored even on failure.

        reset() resets an entire stream. This context instead forks its current
        state for an independent question, without retaining QA or tail updates.
        Adapters must explicitly implement isolation; there is no unsafe default.
        """
        ...

    @abstractmethod
    def observe(self, frames, timestamps): ...

    @abstractmethod
    def answer(self, question, options): ...

    def memory_stats(self):
        return {}

    def answer_metadata(self):
        """Optional adapter-specific readout audit; never used for scoring."""
        return {}

    def runtime_info(self):
        return {}

    def close(self):
        pass
