# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import os.path as osp
import sys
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


def test_get_mminstall_from_pypi_warns_and_returns_empty_on_failure(
        monkeypatch, tmp_path):
    """Failed `pip download` must warn and return '' without exiting."""
    _ensure_stub_modules(monkeypatch)
    install_mod = importlib.import_module('mim.commands.install')

    monkeypatch.setattr(install_mod, 'DEFAULT_CACHE_DIR', str(tmp_path))

    warnings = []
    monkeypatch.setattr(install_mod, 'echo_warning', warnings.append)

    class FailingDownloadCommand:

        def main(self, args):
            return 1

    monkeypatch.setattr(
        install_mod, 'create_command',
        lambda name: FailingDownloadCommand() if name == 'download' else None)

    result = install_mod.get_mminstall_from_pypi('mmdet==2.25.0')
    assert result == ''
    assert any('pip download failed' in w for w in warnings)

    # Also ensure get_mmdeps_from_mmpkg returns '' and does not cache failure.
    deps_text = install_mod.get_mmdeps_from_mmpkg('mmdet', '2.25.0')
    assert deps_text == ''
    cache_file = osp.join(str(tmp_path), 'mminstall', 'mmdet==2.25.0.txt')
    assert not osp.exists(cache_file)


def test_get_mminstall_from_pypi_handles_exception(monkeypatch):
    """Exceptions raised by `pip download` should warn and return ''."""
    _ensure_stub_modules(monkeypatch)
    install_mod = importlib.import_module('mim.commands.install')

    warnings = []
    monkeypatch.setattr(install_mod, 'echo_warning', warnings.append)

    class RaisingDownloadCommand:

        def main(self, args):
            raise RuntimeError('network error')

    monkeypatch.setattr(
        install_mod, 'create_command',
        lambda name: RaisingDownloadCommand() if name == 'download' else None)

    assert install_mod.get_mminstall_from_pypi('mmdet==2.25.0') == ''
    assert any('pip download failed' in w for w in warnings)
