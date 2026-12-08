"""Read-only GPU guard; never stops another process or bypasses availability."""
import os,subprocess

def guard_device(device):
    # CPU-side readers and worker buffers also need headroom; no process is stopped.
    import psutil
    if psutil.virtual_memory().available<2*1024**3:raise ValueError('Less than2GiB available system RAM')
    if not str(device).startswith('cuda'):
        import torch
        torch.set_num_threads(min(4,torch.get_num_threads()))
        return
    import torch
    if not torch.cuda.is_available():raise ValueError('CUDA unavailable; choose CPU or check environment permissions')
    index=int(device.split(':')[1]) if ':' in device else 0;torch.cuda.set_device(index);free,_=torch.cuda.mem_get_info(index)
    if free<3*1024**3:raise ValueError('Less than3GiB free VRAM')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES');token=visible.split(',')[index] if visible else str(index)
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines()
    matching=[s.split(',')[1].strip() for s in lines if s.split(',')[0].strip()==token or s.split(',')[1].strip().startswith(token)]
    if len(matching)!=1:raise ValueError('Ambiguous GPU mapping')
    running=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
    if any(s.split(',')[0].strip()==matching[0] and int(s.split(',')[1])!=os.getpid() for s in running):raise ValueError('Selected GPU is occupied by another process')
