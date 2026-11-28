import importlib
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT2MOTION_DIR = REPO_ROOT / "text2motion"
if str(TEXT2MOTION_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT2MOTION_DIR))


def _make_stub_modules():
    """Return minimal stubs only for third-party deps missing in this test env."""
    stubs = {}

    try:
        import numpy as _np  # noqa: F401
        if not hasattr(_np, "ndarray"):
            raise ImportError("incomplete numpy")
    except Exception:
        np_mod = types.ModuleType("numpy")
        np_mod.ndarray = type("ndarray", (), {})
        np_mod.random = types.SimpleNamespace(seed=lambda *a, **kw: None)
        np_mod.mean = lambda *a, **kw: 0.0
        np_mod.sqrt = lambda x: x
        np_mod.sin = lambda x: x
        np_mod.cos = lambda x: x
        np_mod.pi = 3.141592653589793
        np_mod.array = lambda x, **kw: x
        np_mod.zeros = lambda *a, **kw: []
        np_mod.zeros_like = lambda *a, **kw: []
        np_mod.load = lambda *a, **kw: None
        stubs["numpy"] = np_mod

    try:
        if "numpy" in stubs:
            raise ImportError("torch depends on numpy")
        import torch as _torch  # noqa: F401
    except Exception:
        torch_mod = types.ModuleType("torch")
        dist_mod = types.ModuleType("torch.distributed")
        dist_mod.is_available = lambda: False
        dist_mod.is_initialized = lambda: False
        dist_mod.get_rank = lambda: 0
        dist_mod.get_world_size = lambda: 1
        dist_mod.barrier = lambda: None

        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = type("Module", (), {})
        nn_mod.DataParallel = lambda m, **kw: m
        nn_parallel_mod = types.ModuleType("torch.nn.parallel")
        nn_parallel_mod.DistributedDataParallel = lambda m, **kw: m
        nn_utils_mod = types.ModuleType("torch.nn.utils")
        nn_utils_mod.clip_grad_norm_ = lambda *a, **kw: None
        nn_utils_rnn_mod = types.ModuleType("torch.nn.utils.rnn")
        nn_utils_rnn_mod.pack_padded_sequence = lambda *a, **kw: None
        nn_utils_rnn_mod.pad_packed_sequence = lambda *a, **kw: (None, None)
        nn_func_mod = types.ModuleType("torch.nn.functional")

        optim_mod = types.ModuleType("torch.optim")
        utils_mod = types.ModuleType("torch.utils")
        data_mod = types.ModuleType("torch.utils.data")

        class _DataLoader:
            def __init__(self, dataset, **kwargs):
                self.dataset = dataset
                self.batch_size = kwargs.get("batch_size")
                self.sampler = kwargs.get("sampler")
                self.kwargs = kwargs

        class _Dataset:
            pass

        class _DistributedSampler:
            def __init__(self, dataset, num_replicas=None, rank=None):
                self.dataset = dataset
                self.num_samples = 0
                self.num_replicas = num_replicas or 1
                self.rank = rank or 0
                self.epoch = 0

        data_mod.DataLoader = _DataLoader
        data_mod.Dataset = _Dataset
        data_mod.DistributedSampler = _DistributedSampler
        dataset_mod = types.ModuleType("torch.utils.data.dataset")
        dataset_mod.Dataset = _Dataset
        data_utils_mod = types.ModuleType("torch.utils.data._utils")
        collate_mod = types.ModuleType("torch.utils.data._utils.collate")
        collate_mod.default_collate = lambda x: x

        torch_mod.distributed = dist_mod
        torch_mod.nn = nn_mod
        torch_mod.optim = optim_mod
        torch_mod.utils = utils_mod
        torch_mod.layer_norm = lambda *a, **kw: None
        torch_mod.device = lambda s: s
        torch_mod.multiprocessing = types.SimpleNamespace(
            set_sharing_strategy=lambda *a: None
        )
        torch_mod.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            set_device=lambda *a: None,
            current_device=lambda: 0,
        )
        torch_mod.autograd = types.SimpleNamespace(set_detect_anomaly=lambda *a: None)

        stubs.update({
            "torch": torch_mod,
            "torch.distributed": dist_mod,
            "torch.nn": nn_mod,
            "torch.nn.parallel": nn_parallel_mod,
            "torch.nn.utils": nn_utils_mod,
            "torch.nn.utils.rnn": nn_utils_rnn_mod,
            "torch.nn.functional": nn_func_mod,
            "torch.optim": optim_mod,
            "torch.utils": utils_mod,
            "torch.utils.data": data_mod,
            "torch.utils.data.dataset": dataset_mod,
            "torch.utils.data._utils": data_utils_mod,
            "torch.utils.data._utils.collate": collate_mod,
        })

    for mod_name in ("cv2", "clip", "matplotlib", "matplotlib.pyplot",
                     "matplotlib.animation", "mpl_toolkits",
                     "mpl_toolkits.mplot3d", "mpl_toolkits.mplot3d.art3d",
                     "mpl_toolkits.mplot3d.axes3d", "scipy",
                     "scipy.ndimage", "PIL", "PIL.Image", "tqdm"):
        try:
            if "numpy" in stubs:
                raise ImportError("missing numpy")
            importlib.import_module(mod_name)
        except Exception:
            m = types.ModuleType(mod_name)
            if mod_name == "cv2":
                m.norm = None
            elif mod_name == "matplotlib.animation":
                m.FuncAnimation = object
                m.FFMpegFileWriter = object
            elif mod_name == "mpl_toolkits.mplot3d":
                m.Axes3D = object
            elif mod_name == "mpl_toolkits.mplot3d.art3d":
                m.Poly3DCollection = object
            elif mod_name == "scipy.ndimage":
                m.gaussian_filter = lambda x, **kw: x
            elif mod_name == "PIL.Image":
                m.Image = object
            elif mod_name == "tqdm":
                m.tqdm = lambda x, **kw: x
            stubs[mod_name] = m

    return stubs


def _blocked_mmcv():
    return {
        "mmcv": None,
        "mmcv.runner": None,
        "mmcv.parallel": None,
        "mmcv.utils": None,
    }


def test_options_import_and_parse_without_mmcv():
    env_mods = {**_make_stub_modules(), **_blocked_mmcv()}
    with mock.patch.dict(sys.modules, env_mods):
        mods = ("utils.dist_utils", "options.base_options", "options.train_options")
        for mod in mods:
            sys.modules.pop(mod, None)
        base_options = importlib.import_module("options.base_options")
        train_options = importlib.import_module("options.train_options")

        parser = train_options.TrainCompOptions()
        with mock.patch.object(sys, "argv", ["train.py", "--name", "unit_test"]):
            with (
                mock.patch("os.makedirs"),
                mock.patch("builtins.open", mock.mock_open()),
            ):
                opt = parser.parse()
        assert opt.name == "unit_test"
        assert opt.distributed is False
        assert hasattr(base_options, "BaseOptions")


def test_dataloader_and_dist_info_without_mmcv():
    env_mods = {**_make_stub_modules(), **_blocked_mmcv()}
    with mock.patch.dict(sys.modules, env_mods):
        for mod in (
            "utils.dist_utils",
            "datasets",
            "datasets.dataset",
            "datasets.evaluator",
            "datasets.evaluator_models",
            "datasets.dataloader",
        ):
            sys.modules.pop(mod, None)
        dataloader_mod = importlib.import_module("datasets.dataloader")
        loader = dataloader_mod.build_dataloader(
            dataset=[0, 1, 2, 3],
            samples_per_gpu=2,
            workers_per_gpu=0,
            num_gpus=1,
            dist=False,
            persistent_workers=False,
        )
        assert loader.batch_size == 2
        assert not isinstance(loader.sampler, dataloader_mod.DistributedSampler)


def test_trainer_and_train_module_import_without_mmcv():
    env_mods = {**_make_stub_modules(), **_blocked_mmcv()}
    with mock.patch.dict(sys.modules, env_mods):
        for mod in (
            "utils.dist_utils",
            "models",
            "models.transformer",
            "models.gaussian_diffusion",
            "datasets",
            "datasets.dataset",
            "datasets.evaluator",
            "datasets.evaluator_models",
            "datasets.dataloader",
            "trainers",
            "trainers.ddpm_trainer",
            "tools.train",
        ):
            sys.modules.pop(mod, None)
        ddpm_trainer = importlib.import_module("trainers.ddpm_trainer")
        train_mod = importlib.import_module("tools.train")
        assert hasattr(ddpm_trainer, "DDPMTrainer")
        assert hasattr(train_mod, "build_models")


def test_dist_utils_fallback_and_slurm_error():
    env_mods = {**_make_stub_modules(), **_blocked_mmcv()}
    with mock.patch.dict(sys.modules, env_mods):
        sys.modules.pop("utils.dist_utils", None)
        dist_utils = importlib.import_module("utils.dist_utils")
        assert dist_utils.get_dist_info() == (0, 1)

        with mock.patch.object(dist_utils.dist, "is_available", return_value=True), \
             mock.patch.object(dist_utils.dist, "is_initialized", return_value=True), \
             mock.patch.object(dist_utils.dist, "get_rank", return_value=2), \
             mock.patch.object(dist_utils.dist, "get_world_size", return_value=4):
            assert dist_utils.get_dist_info() == (2, 4)

        with pytest.raises(ImportError, match="mmcv-full"):
            dist_utils.init_dist_slurm()

