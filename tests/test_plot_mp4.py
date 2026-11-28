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


class _FakeArray:
    def __init__(self, data):
        self._data = data

    @property
    def shape(self):
        if not self._data:
            return (0,)
        if isinstance(self._data[0], list):
            if self._data[0] and isinstance(self._data[0][0], list):
                return (len(self._data), len(self._data[0]), len(self._data[0][0]))
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    def copy(self):
        return _FakeArray([
            [list(c) for c in row] if isinstance(row, list) else row
            for row in self._data
        ])

    def reshape(self, *shape):
        return self

    def min(self, axis=None):
        if axis == 0 and isinstance(self._data[0], list):
            return _FakeArray(self._data[0])
        return _FakeArray([0.0, 0.0, 0.0])

    def max(self, axis=None):
        if axis == 0 and isinstance(self._data[0], list):
            return _FakeArray(self._data[0])
        return _FakeArray([1.0, 1.0, 1.0])

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if any(isinstance(k, (slice, list, type(Ellipsis))) for k in key):
                return self
            return 0.0
        return 0.0

    def __setitem__(self, key, value):
        pass

    def __sub__(self, other):
        return self

    def __isub__(self, other):
        return self


def _load_plot_script(extra_mods=None):
    np_mod = types.ModuleType("numpy")
    np_mod.ndarray = _FakeArray
    np_mod.uint8 = int
    np_mod.asarray = lambda x, dtype=None: x
    np_mod.zeros_like = lambda x: x
    np_mod.mean = lambda x: 0.0

    class _FakeCanvas:
        def draw(self):
            pass

        def buffer_rgba(self):
            return _FakeArray([[[0, 0, 0, 255]] * 4 for _ in range(3)])

    class _FakeFig:
        def __init__(self):
            self.canvas = _FakeCanvas()

        def suptitle(self, *a, **kw):
            pass

    class _FakeAx:
        def __init__(self, fig):
            self.lines = []
            self.collections = []
            self.dist = 7.5

        def set_xlim3d(self, *a):
            pass

        def set_ylim3d(self, *a):
            pass

        def set_zlim3d(self, *a):
            pass

        def grid(self, *a, **kw):
            pass

        def add_collection3d(self, *a):
            pass

        def view_init(self, *a, **kw):
            pass

        def plot3D(self, *a, **kw):
            pass

        def set_xticklabels(self, *a):
            pass

        def set_yticklabels(self, *a):
            pass

        def set_zticklabels(self, *a):
            pass

    class _FakeWriters:
        def is_available(self, name):
            return False

    class _FakeFuncAnimation:
        def __init__(self, fig, func, frames=None, interval=None, repeat=False):
            self.fig = fig
            self.func = func
            self.frames = frames

        def save(self, path, fps=None):
            if str(path).lower().endswith(".mp4"):
                raise ValueError(f"unknown file extension: {path}")

    mpl_mod = types.ModuleType("matplotlib")
    mpl_mod.use = lambda *a: None
    plt_mod = types.ModuleType("matplotlib.pyplot")
    plt_mod.figure = lambda *a, **kw: _FakeFig()
    plt_mod.axis = lambda *a: None
    plt_mod.close = lambda *a: None

    anim_mod = types.ModuleType("matplotlib.animation")
    anim_mod.FuncAnimation = _FakeFuncAnimation
    anim_mod.FFMpegFileWriter = object
    anim_mod.writers = _FakeWriters()
    mpl_mod.pyplot = plt_mod
    mpl_mod.animation = anim_mod

    mplot3d = types.ModuleType("mpl_toolkits.mplot3d")
    mplot3d.Axes3D = _FakeAx
    art3d = types.ModuleType("mpl_toolkits.mplot3d.art3d")
    art3d.Poly3DCollection = lambda verts: types.SimpleNamespace(
        set_facecolor=lambda *a: None
    )
    axes3d = types.ModuleType("mpl_toolkits.mplot3d.axes3d")
    axes3d.Axes3D = _FakeAx

    stubs = {
        "numpy": np_mod,
        "matplotlib": mpl_mod,
        "matplotlib.pyplot": plt_mod,
        "matplotlib.animation": anim_mod,
        "mpl_toolkits": types.ModuleType("mpl_toolkits"),
        "mpl_toolkits.mplot3d": mplot3d,
        "mpl_toolkits.mplot3d.art3d": art3d,
        "mpl_toolkits.mplot3d.axes3d": axes3d,
    }

    if extra_mods:
        stubs.update(extra_mods)

    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("utils.plot_script", None)
        mod = importlib.import_module("utils.plot_script")
        return mod, stubs


def _sample_joints():
    return _FakeArray([[[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]] for _ in range(3)])


def test_mp4_uses_cv2_fallback_when_ffmpeg_unavailable(tmp_path):
    written_frames = []
    released = []

    class _FakeWriter:
        def isOpened(self):
            return True

        def write(self, frame):
            written_frames.append(frame)

        def release(self):
            released.append(True)

    cv2_stub = types.ModuleType("cv2")
    cv2_stub.COLOR_RGB2BGR = 4
    cv2_stub.cvtColor = lambda img, code: img
    cv2_stub.VideoWriter_fourcc = lambda *chars: "mp4v"
    cv2_stub.VideoWriter = mock.Mock(return_value=_FakeWriter())

    plot_script, stubs = _load_plot_script({"cv2": cv2_stub})
    out_mp4 = tmp_path / "sample.mp4"

    with mock.patch.dict(sys.modules, stubs):
        with mock.patch.object(
            plot_script.matplotlib.animation.writers,
            "is_available",
            return_value=False,
        ):
            plot_script.plot_3d_motion(
                out_mp4,
                [[0, 1]],
                _sample_joints(),
                "walking",
                fps=20,
            )

    assert len(written_frames) == 3
    assert released == [True]
    cv2_stub.VideoWriter.assert_called_once_with(
        str(out_mp4), "mp4v", 20.0, (4, 3)
    )


def test_mp4_raises_clear_error_when_ffmpeg_and_cv2_unavailable(tmp_path):
    plot_script, stubs = _load_plot_script({"cv2": None})
    out_mp4 = tmp_path / "sample.mp4"

    with mock.patch.dict(sys.modules, stubs):
        with mock.patch.object(
            plot_script.matplotlib.animation.writers,
            "is_available",
            return_value=False,
        ):
            with pytest.raises(RuntimeError, match="ffmpeg"):
                plot_script.plot_3d_motion(
                    str(out_mp4),
                    [[0, 1]],
                    _sample_joints(),
                    "walking",
                    fps=20,
                )


def test_mp4_raises_clear_error_when_videowriter_fails_to_open(tmp_path):
    released = []

    class _ClosedWriter:
        def isOpened(self):
            return False

        def release(self):
            released.append(True)

    cv2_stub = types.ModuleType("cv2")
    cv2_stub.COLOR_RGB2BGR = 4
    cv2_stub.cvtColor = lambda img, code: img
    cv2_stub.VideoWriter_fourcc = lambda *chars: "mp4v"
    cv2_stub.VideoWriter = mock.Mock(return_value=_ClosedWriter())

    plot_script, stubs = _load_plot_script({"cv2": cv2_stub})
    out_mp4 = tmp_path / "sample.mp4"

    with mock.patch.dict(sys.modules, stubs):
        with mock.patch.object(
            plot_script.matplotlib.animation.writers,
            "is_available",
            return_value=False,
        ):
            with pytest.raises(RuntimeError, match="VideoWriter"):
                plot_script.plot_3d_motion(
                    str(out_mp4),
                    [[0, 1]],
                    _sample_joints(),
                    "walking",
                    fps=20,
                )

    assert released == [True]


def test_mp4_uses_func_animation_when_ffmpeg_available(tmp_path):
    plot_script, stubs = _load_plot_script()
    out_mp4 = tmp_path / "sample.mp4"

    with mock.patch.dict(sys.modules, stubs):
        with (
            mock.patch.object(
                plot_script.matplotlib.animation.writers,
                "is_available",
                return_value=True,
            ),
            mock.patch.object(
                plot_script.FuncAnimation,
                "save",
                autospec=True,
            ) as mock_save,
        ):
            plot_script.plot_3d_motion(
                str(out_mp4),
                [[0, 1]],
                _sample_joints(),
                "walking",
                fps=20,
            )

    mock_save.assert_called_once()
    assert mock_save.call_args[0][1] == str(out_mp4)


def test_gif_still_uses_func_animation_save(tmp_path):
    plot_script, stubs = _load_plot_script()
    out_gif = tmp_path / "sample.gif"

    with mock.patch.dict(sys.modules, stubs):
        with mock.patch.object(
            plot_script.FuncAnimation,
            "save",
            autospec=True,
        ) as mock_save:
            plot_script.plot_3d_motion(
                str(out_gif),
                [[0, 1]],
                _sample_joints(),
                "walking",
                fps=20,
            )

    mock_save.assert_called_once()
    assert mock_save.call_args[0][1] == str(out_gif)
