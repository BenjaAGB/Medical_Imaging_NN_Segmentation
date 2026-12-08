import os,json,random,hashlib
from pathlib import Path
import numpy as np
import torch

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def atomic_save(value,path):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)


def env_info(device):
    return {'python':__import__('sys').version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
      'cuda_available':torch.cuda.is_available(),'cuda_devices_visible':torch.cuda.device_count(),
      'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'device':str(device),'pid':os.getpid(),
      'GPU':torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
      'amp_dtype':'bf16' if str(device).startswith('cuda') and torch.cuda.is_bf16_supported() else 'fp16' if str(device).startswith('cuda') else None,
      'deterministic_algorithms':True,'limitations':'Same software/hardware expected; CUDA reproducibility across versions not guaranteed.'}

