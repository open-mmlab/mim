# Copyright (c) OpenMMLab. All rights reserved.
import importlib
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


def test_mim_extra_marker_evaluates_true_without_active_extra(monkeypatch):
    """pip >= 24.1 evaluates req.marker with extra='' on returned deps;
    ensure extra == 'mim' does not cause dependencies to be ignored."""
    _ensure_stub_modules(monkeypatch)
    install_mod = importlib.import_module('mim.commands.install')

    from packaging.requirements import Requirement
    from pip._internal.metadata.importlib import Distribution

    def _base_iter_dependencies(self, extras=()):
        if 'mim' in extras:
            return [
                Requirement('mmcv>=2.0.0rc4; extra == "mim"'),
                Requirement(
                    'mmengine>=0.7.0; python_version >= "3.7" '
                    'and extra == "mim"'),
                Requirement(
                    'legacy-pkg>=1.0; python_version < "3.0" '
                    'and extra == "mim"'),
                Requirement(
                    'os-pkg>=1.0; (os_name == "posix" or os_name == "nt") '
                    'and extra == "mim"'),
                Requirement(
                    'or-pkg>=1.0; extra == "mim" or extra == "all"'),
            ]
        return [Requirement('numpy')]

    monkeypatch.setattr(Distribution, 'iter_dependencies',
                        _base_iter_dependencies)

    class FakeDist(Distribution):

        def __init__(self):
            self.canonical_name = 'mmpretrain'
            self.version = '1.2.0'

        def iter_provided_extras(self):
            return ['mim']

    with install_mod.patch_importlib_distribution():
        deps = list(FakeDist().iter_dependencies())

    by_name = {req.name: req for req in deps}
    assert set(by_name) == {
        'numpy', 'mmcv', 'mmengine', 'legacy-pkg', 'os-pkg', 'or-pkg'
    }

    # Without active 'mim' extra (as pip >= 24.1 evaluates), mmcv and mmengine
    # must evaluate to True, while python_version markers stay intact.
    assert by_name['mmcv'].marker is None
    assert by_name['or-pkg'].marker is None
    assert by_name['mmengine'].marker is not None
    assert by_name['mmengine'].marker.evaluate() is True
    assert by_name['os-pkg'].marker is not None
    assert by_name['os-pkg'].marker.evaluate() is True
    assert by_name['legacy-pkg'].marker is not None
    assert by_name['legacy-pkg'].marker.evaluate() is False


def test_pkg_resources_mim_extra_marker_stripped(monkeypatch):
    """Ensure pkg_resources patch also strips extra == 'mim' markers."""
    _ensure_stub_modules(monkeypatch)
    install_mod = importlib.import_module('mim.commands.install')

    from packaging.requirements import Requirement
    from pip._vendor.pkg_resources import Distribution

    def _base_requires(self, extras=()):
        if 'mim' in extras:
            return [Requirement('mmcv>=2.0.0rc4; extra == "mim"')]
        return [Requirement('numpy')]

    monkeypatch.setattr(Distribution, 'requires', _base_requires)

    class FakeDist(Distribution):

        def __init__(self):
            self.project_name = 'mmpretrain'
            self.version = '1.2.0'
            self.extras = ['mim']

    with install_mod.patch_pkg_resources_distribution():
        deps = list(FakeDist().requires())

    by_name = {req.name: req for req in deps}
    assert set(by_name) == {'numpy', 'mmcv'}
    assert by_name['mmcv'].marker is None
