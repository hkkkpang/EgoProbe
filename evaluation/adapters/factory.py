"""Lightweight adapter lookup; model dependencies load only during inference."""


def adapter_class(name):
    if name == 'videochat_flash':
        from evaluation.adapters.videochat_flash.adapter import VideoChatFlashAdapter
        return VideoChatFlashAdapter
    if name == 'llava_onevision2':
        from evaluation.adapters.llava_onevision2.adapter import LlavaOneVision2Adapter
        return LlavaOneVision2Adapter
    if name == 'qwen35':
        from evaluation.adapters.qwen35.adapter import Qwen35Adapter
        return Qwen35Adapter
    if name == 'internvl35':
        from evaluation.adapters.internvl35.adapter import InternVL35Adapter
        return InternVL35Adapter
    if name == 'eventmemagent':
        from evaluation.adapters.eventmemagent.adapter import EventMemAgentAdapter
        return EventMemAgentAdapter
    if name == 'streamforest':
        from evaluation.adapters.streamforest.adapter import StreamForestAdapter
        return StreamForestAdapter
    if name == 'oasis':
        from evaluation.adapters.oasis.adapter import OasisAdapter
        return OasisAdapter
    if name == 'hermes_qwen':
        from evaluation.adapters.hermes_qwen.adapter import HermesQwenAdapter
        return HermesQwenAdapter
    if name == 'streaming_vlm':
        from evaluation.adapters.streaming_vlm.adapter import StreamingVLMAdapter
        return StreamingVLMAdapter
    raise ValueError(f'Unsupported adapter: {name}')
