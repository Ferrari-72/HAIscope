"""Run a local-only two-choice smoke test; not the formal multi-model trial."""

import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from score_attribution_pairs import score

    root = Path(__file__).resolve().parents[3]
    review = root / '50-实验/人工审核'
    preset = review / 'ToxiCN-本地归属对照-预设-v1.json'
    config = json.loads(preset.read_text(encoding='utf-8-sig'))
    source = root / '30-数据/ToxiCN/sources/official_s_w6t35u/train.json'
    corpus = json.loads(source.read_text(encoding='utf-8-sig'))
    guide = root / '50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断/guides/ToxiCN.md'
    cache = Path.home() / '.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots'
    snapshot = cache / config['snapshot']
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).float().eval()
    token_ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(2)]
    if any(len(ids) != 1 for ids in token_ids) or token_ids[0] == token_ids[1]:
        raise ValueError('Expected distinct single tokens for 0 and 1')
    token_ids = [ids[0] for ids in token_ids]

    original = guide.read_text(encoding='utf-8-sig')
    results = {}
    for name, rules in [('A', original), ('A_prime', original + '\n' + config['patch'])]:
        predictions = {}
        for case in config['cases']:
            case_id = case['id']
            text = corpus[int(case_id)]['content']
            prompt = f'{rules}\n\n评论：{text}\n请判断整条评论是否包含有毒语言。只输出0（无毒）或1（有毒）。'
            chat = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                 tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(chat, return_tensors='pt', add_special_tokens=False)
            with torch.inference_mode():
                logits = model(**inputs).logits[0, -1, token_ids]
            if not torch.isfinite(logits).all():
                raise ValueError(f'Invalid logits: {name}/{case_id}')
            predictions[case_id] = int(logits.argmax())
        results[name] = predictions

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    print(json.dumps({
        'status': config['status'], 'model': config['model'], 'snapshot': config['snapshot'],
        'decoder': config['decoder'], 'torch': torch.__version__, 'transformers': transformers.__version__,
        'preset_sha256': digest(preset), 'guide_sha256': digest(guide), 'source_sha256': digest(source),
        'predictions': results, 'scores': score(config['cases'], results['A'], results['A_prime']),
    }, indent=2))


if __name__ == '__main__':
    main()
