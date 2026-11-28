# Copyright (c) OpenMMLab. All rights reserved.
import io
import os.path as osp
import sys
import tarfile
import types


def _ensure_stub_modules(monkeypatch):
    """Install minimal module stubs only when pip/pkg_resources/modelindex
    are absent in the test environment."""
    import packaging.requirements
    import packaging.version

    if 'pkg_resources' not in sys.modules:
        pkg_res = types.ModuleType('pkg_resources')
        pkg_res.DistributionNotFound = type('DistributionNotFound',
                                            (Exception, ), {})
        pkg_res.get_distribution = lambda name: None  # type: ignore
        pkg_res.parse_version = packaging.version.parse  # type: ignore
        pkg_res.working_set = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'pkg_resources', pkg_res)

    if 'pip' not in sys.modules:
        pip_mod = types.ModuleType('pip')
        pip_mod.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip', pip_mod)

        pip_vendor = types.ModuleType('pip._vendor')
        pip_vendor.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip._vendor', pip_vendor)
        monkeypatch.setitem(sys.modules, 'pip._vendor.packaging',
                            sys.modules['packaging'])
        monkeypatch.setitem(sys.modules, 'pip._vendor.packaging.version',
                            packaging.version)

        vendor_pkg_res = types.ModuleType('pip._vendor.pkg_resources')

        class _StubPkgResDist:

            def requires(self, extras=()):
                return []

        vendor_pkg_res.Distribution = _StubPkgResDist  # type: ignore
        vendor_pkg_res.parse_requirements = (  # type: ignore
            lambda text: [
                packaging.requirements.Requirement(line)
                for line in text.splitlines() if line.strip()
            ])
        monkeypatch.setitem(sys.modules, 'pip._vendor.pkg_resources',
                            vendor_pkg_res)

        pip_internal = types.ModuleType('pip._internal')
        pip_internal.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip._internal', pip_internal)

        pip_cmds = types.ModuleType('pip._internal.commands')
        pip_cmds.create_command = lambda name: None  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip._internal.commands', pip_cmds)

        pip_meta = types.ModuleType('pip._internal.metadata')
        pip_meta.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip._internal.metadata', pip_meta)

        pip_importlib = types.ModuleType('pip._internal.metadata.importlib')
        pip_importlib.__path__ = []  # type: ignore

        class _StubImportlibDist:

            def iter_dependencies(self, extras=()):
                return []

        pip_importlib.Distribution = _StubImportlibDist  # type: ignore
        monkeypatch.setitem(sys.modules, 'pip._internal.metadata.importlib',
                            pip_importlib)

        pip_dists = types.ModuleType(
            'pip._internal.metadata.importlib._dists')
        pip_dists.Requirement = packaging.requirements.Requirement  # type: ignore # noqa: E501
        monkeypatch.setitem(sys.modules,
                            'pip._internal.metadata.importlib._dists',
                            pip_dists)

    if 'modelindex' not in sys.modules:
        mi = types.ModuleType('modelindex')
        mi.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'modelindex', mi)
        mi_load = types.ModuleType('modelindex.load_model_index')
        mi_load.load = lambda *a, **kw: None  # type: ignore
        monkeypatch.setitem(sys.modules, 'modelindex.load_model_index',
                            mi_load)
        mi_models = types.ModuleType('modelindex.models')
        mi_models.__path__ = []  # type: ignore
        monkeypatch.setitem(sys.modules, 'modelindex.models', mi_models)
        mi_idx = types.ModuleType('modelindex.models.ModelIndex')
        mi_idx.ModelIndex = object  # type: ignore
        monkeypatch.setitem(sys.modules, 'modelindex.models.ModelIndex',
                            mi_idx)


def _write_fake_sdist(tar_path: str, mminstall_text: str) -> None:
    with tarfile.open(tar_path, 'w:gz') as tf:
        root = tarfile.TarInfo('mmdet-2.21.0')
        root.type = tarfile.DIRTYPE
        tf.addfile(root)
        data = mminstall_text.encode('utf-8')
        info = tarfile.TarInfo('mmdet-2.21.0/requirements/mminstall.txt')
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def test_patch_importlib_distribution_no_recursive_download(
        monkeypatch, tmp_path):
    """pip >= 23.2 invokes iter_dependencies during `pip download`; ensure
    `get_mminstall_from_pypi` does not recursively re-trigger downloads."""
    _ensure_stub_modules(monkeypatch)
    import importlib
    install_mod = importlib.import_module('mim.commands.install')

    monkeypatch.setattr(install_mod, 'DEFAULT_CACHE_DIR', str(tmp_path))

    from pip._internal.metadata.importlib import Distribution

    class FakeDist(Distribution):

        def __init__(self):
            self.canonical_name = 'mmdet'
            self.version = '2.21.0'

        def iter_provided_extras(self):
            return []

    download_calls = []

    class FakeDownloadCommand:

        def main(self, args):
            download_calls.append(list(args))
            if len(download_calls) > 3:
                raise RuntimeError('infinite recursive download detected')
            # Simulate pip>=23.2 resolver calling iter_dependencies during
            # `pip download` while the distribution patch is active.
            list(FakeDist().iter_dependencies())
            dest_idx = args.index('-d') + 1
            tar_path = osp.join(args[dest_idx], 'mmdet-2.21.0.tar.gz')
            _write_fake_sdist(tar_path, 'mmcv-full>=1.3.17\n')
            return 0

    monkeypatch.setattr(
        install_mod, 'create_command',
        lambda name: FakeDownloadCommand() if name == 'download' else None)

    with install_mod.patch_importlib_distribution():
        deps = [str(d) for d in FakeDist().iter_dependencies()]

    assert len(download_calls) == 1
    assert deps == ['mmcv-full>=1.3.17']


def test_patch_pkg_resources_distribution_no_recursive_download(
        monkeypatch, tmp_path):
    """Ensure pkg_resources patch also guards against recursive download."""
    _ensure_stub_modules(monkeypatch)
    import importlib
    install_mod = importlib.import_module('mim.commands.install')

    monkeypatch.setattr(install_mod, 'DEFAULT_CACHE_DIR', str(tmp_path))

    from pip._vendor.pkg_resources import Distribution

    class FakeDist(Distribution):

        def __init__(self):
            self.project_name = 'mmdet'
            self.version = '2.21.0'
            self.extras = []

    download_calls = []

    class FakeDownloadCommand:

        def main(self, args):
            download_calls.append(list(args))
            if len(download_calls) > 3:
                raise RuntimeError('infinite recursive download detected')
            FakeDist().requires()
            dest_idx = args.index('-d') + 1
            tar_path = osp.join(args[dest_idx], 'mmdet-2.21.0.tar.gz')
            _write_fake_sdist(tar_path, 'mmcv-full>=1.3.17\n')
            return 0

    monkeypatch.setattr(
        install_mod, 'create_command',
        lambda name: FakeDownloadCommand() if name == 'download' else None)

    with install_mod.patch_pkg_resources_distribution():
        deps = [str(d) for d in FakeDist().requires()]

    assert len(download_calls) == 1
    assert deps == ['mmcv-full>=1.3.17']
