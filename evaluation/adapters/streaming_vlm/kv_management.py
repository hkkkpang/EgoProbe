"""Official KV helpers mechanically extracted from inference.py; bodies unchanged."""
import torch
from streaming_vlm.utils.get_qwen_range import TOKEN_IDS, get_qwen_range

def prune_id_and_kv_cache(input_ids, past_key_values, start_index, end_index):
    # Closed interval
    input_ids = torch.cat([input_ids[:,:start_index], input_ids[:,end_index+1:]],dim=1)

    for i, (k_layer, v_layer) in enumerate(past_key_values):
        seq_len = k_layer.shape[2]
        indices_to_keep = list(range(start_index)) + list(range(end_index + 1, seq_len))
        indices_tensor = torch.tensor(indices_to_keep, device=k_layer.device)
        past_key_values.key_cache[i] = torch.index_select(k_layer, 2, indices_tensor)
        past_key_values.value_cache[i] = torch.index_select(v_layer, 2, indices_tensor)

    return input_ids, past_key_values

def contiguous_id_and_kv(input_ids, past_key_values):
    input_ids = input_ids.contiguous()
    for i, (k_layer, v_layer) in enumerate(past_key_values):
        past_key_values.key_cache[i] = k_layer.contiguous()
        past_key_values.value_cache[i] = v_layer.contiguous()
    return input_ids, past_key_values

def process_past_kv(past_key_values, i, text_round, visual_round, full_conversation_history, prev_generated_ids,
                    assistant_start_bias, assistant_end_bias, recent_video_window_clips, recent_pixel_values_videos,
                    text_sink,text_sliding_window):

    if i>=text_round:
        # Move the assistant text generated later into "previous text"
        if full_conversation_history[0]['role'] != 'previous text':
            breakpoint()
        assert full_conversation_history[0]['role'] == 'previous text'
        assert full_conversation_history[-2*text_round]['role'] == 'user'
        assert full_conversation_history[-(2*text_round-1)]['role'] == 'assistant' # The last pattern must be ... User Assistant User Assistant; from the end, find the first assistant
        full_conversation_history[0]['content'] += full_conversation_history[-(2*text_round-1)]['content'][:-4] # Remove the trailing " ..."

        def resort_id_and_kv(input_ids, past_key_values, src_start_idx, src_end_idx, dst_idx):
            # Move from src_start_idx..src_end_idx to after dst_idx
            assert  dst_idx < src_start_idx <= src_end_idx
            input_ids = torch.cat([input_ids[:,:dst_idx+1], input_ids[:,src_start_idx:src_end_idx+1], input_ids[:,dst_idx+1:src_start_idx], input_ids[:,src_end_idx+1:]],dim=1)
            
            for i, (k_layer, v_layer) in enumerate(past_key_values):
                past_key_values.key_cache[i] = torch.cat([k_layer[:,:,:dst_idx+1], k_layer[:,:,src_start_idx:src_end_idx+1], k_layer[:,:,dst_idx+1:src_start_idx], k_layer[:,:,src_end_idx+1:]],dim=2)
                past_key_values.value_cache[i] = torch.cat([v_layer[:,:,:dst_idx+1], v_layer[:,:,src_start_idx:src_end_idx+1], v_layer[:,:,dst_idx+1:src_start_idx], v_layer[:,:,src_end_idx+1:]],dim=2)
            return input_ids, past_key_values

        assistant_text_start_idx, assistant_text_end_idx = get_qwen_range(prev_generated_ids, 'assistant', 0)

        previous_text_start_idx, previous_text_end_idx = get_qwen_range(prev_generated_ids, 'previous text', 0, contain_lf=False)

        if prev_generated_ids[0,assistant_text_end_idx] == TOKEN_IDS["\n"]:
            src_start_idx = assistant_text_start_idx+assistant_start_bias
            src_end_idx = assistant_text_end_idx-assistant_end_bias-1
        else:
            src_start_idx = assistant_text_start_idx+assistant_start_bias
            src_end_idx = assistant_text_end_idx-assistant_end_bias
        if src_start_idx <= src_end_idx:
            prev_generated_ids,past_key_values = resort_id_and_kv(prev_generated_ids, past_key_values, src_start_idx, src_end_idx, previous_text_end_idx-1)

        # Prune: delete user_text and assistant formatting
        for k,item in enumerate(full_conversation_history[-2*text_round]['content']):
            if item['type'] == 'text':
                del full_conversation_history[-2*text_round]['content'][k] # In livecc format, the first text is "time xx-xx"; just delete the first one to avoid removing the first query
                break
        
        del full_conversation_history[-(2*text_round-1)]
        if visual_round > text_round:
            # If more visual rounds are kept than text rounds, delete this text round separately;
            # otherwise, delete the entire user at the end
            user_text_start_idx, user_text_end_idx = get_qwen_range(prev_generated_ids, 'user_text', -text_round, contain_lf=False)
            prev_generated_ids,past_key_values = prune_id_and_kv_cache(prev_generated_ids, past_key_values, user_text_start_idx, user_text_end_idx)
        try:
            assistant_text_start_idx, assistant_text_end_idx = get_qwen_range(prev_generated_ids, 'assistant', -text_round)
        except Exception as e:
            breakpoint()
        prev_generated_ids,past_key_values = prune_id_and_kv_cache(prev_generated_ids, past_key_values, assistant_text_start_idx, assistant_text_end_idx)

    if i >= visual_round :
        recent_video_window_clips.pop(0)
        recent_pixel_values_videos.pop(0)
        if visual_round < text_round:
            # Similarly:
            # If more text rounds are kept than visual rounds, delete this visual round separately;
            # otherwise, delete the entire user at the end
            if visual_round >= text_round:
                full_conversation_history[1]['content'] = [item for item in full_conversation_history[1]['content'] if item['type']!='video']
            else:
                full_conversation_history[-2*visual_round]['content'] = [item for item in full_conversation_history[-2*visual_round]['content'] if item['type']!='video']
            
            video_token_start_index, video_token_end_index = get_qwen_range(prev_generated_ids, 'vision', 0)
            prev_generated_ids, past_key_values = prune_id_and_kv_cache(prev_generated_ids, past_key_values, video_token_start_index, video_token_end_index)
    
    if i >= max(visual_round,text_round):
        # If both the vision and text of this round have been deleted, then delete the entire block
        del full_conversation_history[1]
        user_start_idx, user_end_idx = get_qwen_range(prev_generated_ids, 'user', 0)
        prev_generated_ids, past_key_values = prune_id_and_kv_cache(prev_generated_ids, past_key_values, user_start_idx, user_end_idx)

    if i > 0: 
        if text_sink is not None or text_sliding_window is not None:
            previous_text_start_idx, previous_text_end_idx = get_qwen_range(prev_generated_ids, 'previous text', 0)
            cut_start_idx = previous_text_start_idx + text_sink + 4 if text_sink is not None else previous_text_start_idx
            cut_end_idx = previous_text_end_idx - text_sliding_window - 1 if text_sliding_window is not None else previous_text_end_idx
            # 4 and 1 are magic numbers because the structure of "previous text" cannot be broken. (<|im_start|>previous text\n ... <|im_end|>)
            if cut_start_idx <= cut_end_idx:
                prev_generated_ids, past_key_values = prune_id_and_kv_cache(prev_generated_ids, past_key_values, cut_start_idx, cut_end_idx)
        prev_generated_ids, past_key_values = contiguous_id_and_kv(prev_generated_ids, past_key_values)
    
    return past_key_values, prev_generated_ids, recent_video_window_clips, recent_pixel_values_videos
