# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import importlib.abc
import importlib.machinery
import os.path as osp
import sys
import types


class _BrokenImpImporterLoader(importlib.abc.Loader):

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise AttributeError(
            "module 'pkgutil' has no attribute 'ImpImporter'")


class _BrokenMetaPathFinder(importlib.abc.MetaPathFinder):

    def __init__(self, target_names):
        self.target_names = set(target_names)

    def find_spec(self, fullname, path, target=None):
        if fullname in self.target_names:
            return importlib.machinery.ModuleSpec(
                fullname, _BrokenImpImporterLoader())
        return None


def test_import_mim_when_setuptools_raises_attribute_error(
        monkeypatch, tmp_path):
    """Simulate Python 3.12 with legacy setuptools missing ImpImporter."""
    finder = _BrokenMetaPathFinder({'setuptools', 'pkg_resources'})
    monkeypatch.setattr(sys, 'meta_path', [finder] + list(sys.meta_path))
    monkeypatch.delitem(sys.modules, 'setuptools', raising=False)
    monkeypatch.delitem(sys.modules, 'pkg_resources', raising=False)

    # Provide lightweight stubs if optional runtime deps are absent.
    import packaging.version
    for mod_name in ('pip', 'pip._vendor', 'pip._vendor.pkg_resources',
                     'pip._vendor.packaging', 'pip._vendor.packaging.version',
                     'pip._internal', 'pip._internal.commands',
                     'modelindex', 'modelindex.load_model_index',
                     'modelindex.models', 'modelindex.models.ModelIndex'):
        if mod_name not in sys.modules:
            if mod_name == 'pip._vendor.packaging':
                monkeypatch.setitem(sys.modules, mod_name, packaging)
                continue
            if mod_name == 'pip._vendor.packaging.version':
                monkeypatch.setitem(sys.modules, mod_name, packaging.version)
                continue
            mod = types.ModuleType(mod_name)
            if mod_name == 'pip._internal.commands':
                mod.create_command = lambda *a, **kw: None  # type: ignore
            if mod_name == 'modelindex.load_model_index':
                mod.load = lambda *a, **kw: None  # type: ignore
            if mod_name == 'modelindex.models.ModelIndex':
                mod.ModelIndex = object  # type: ignore
            monkeypatch.setitem(sys.modules, mod_name, mod)

    for name in list(sys.modules):
        if name == 'mim' or name.startswith('mim.'):
            monkeypatch.delitem(sys.modules, name, raising=False)

    import mim
    import mim.commands.list as mim_list
    import mim.utils.utils as mim_utils

    assert hasattr(mim, 'list_package')
    assert mim_utils.is_installed('pytest')
    assert mim_utils.is_installed('nonexistent-pkg-xyz-12345') is False
    assert isinstance(mim_utils.get_installed_version('pytest'), str)
    assert osp.exists(mim_utils.get_installed_path('pytest'))

    # Create a synthetic package with .mim/model-index.yml to exercise
    # parse_home_page, package2module, and list_package(all=False).
    pkg_dir = tmp_path / 'fakemmpkg'
    (pkg_dir / '.mim').mkdir(parents=True)
    (pkg_dir / '.mim' / 'model-index.yml').write_text('')
    dist_info = tmp_path / 'fake_mmpkg-1.2.3.dist-info'
    dist_info.mkdir()
    (dist_info / 'METADATA').write_text(
        'Metadata-Version: 2.1\n'
        'Name: fake-mmpkg\n'
        'Version: 1.2.3\n'
        'Home-page: https://github.com/open-mmlab/fakemmpkg\n')
    (dist_info / 'top_level.txt').write_text('fakemmpkg\n')
    monkeypatch.syspath_prepend(str(tmp_path))

    assert mim_utils.is_installed('fake-mmpkg')
    assert mim_utils.get_installed_version('fake-mmpkg') == '1.2.3'
    assert mim_utils.parse_home_page(
        'fake-mmpkg') == 'https://github.com/open-mmlab/fakemmpkg'
    assert mim_utils.package2module('fake-mmpkg') == 'fakemmpkg'
    assert osp.normpath(mim_utils.get_installed_path('fake-mmpkg')) == (
        osp.normpath(str(pkg_dir)))

    mm_pkgs = mim_list.list_package(all=False)
    assert ('fake-mmpkg', '1.2.3',
            'https://github.com/open-mmlab/fakemmpkg') in mm_pkgs

    all_pkgs = mim_list.list_package(all=True)
    assert any(name == 'pytest' for name, *_ in all_pkgs)

    importlib.reload(mim_utils)
    importlib.reload(mim_list)
    assert mim_utils.is_installed('pytest')
