import torch.distributed as dist


def get_dist_info():
    """Return (rank, world_size) using mmcv when available, else torch.distributed."""
    try:
        from mmcv.runner import get_dist_info as _mmcv_get_dist_info
        return _mmcv_get_dist_info()
    except ImportError:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1


def init_dist_slurm():
    """Initialize SLURM distributed process group using mmcv when available."""
    try:
        from mmcv.runner import init_dist
    except ImportError as exc:
        raise ImportError(
            "Distributed SLURM training requires mmcv-full>=1.3.17,<1.6.0."
        ) from exc
    init_dist('slurm')
