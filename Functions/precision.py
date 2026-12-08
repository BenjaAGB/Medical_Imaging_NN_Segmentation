import torch,contextlib

def autocast(c):
    if str(c['device']).startswith('cuda') and c.get('amp',True):
        dtype={'bf16':torch.bfloat16,'fp16':torch.float16}.get(c.get('precision'),torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        return torch.amp.autocast('cuda',dtype=dtype)
    return contextlib.nullcontext()

