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
        vendor_pkg_res.Distribution = type('Distribution', (), {})  # type: ignore # noqa: E501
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


def _make_metadata():
    ns = types.SimpleNamespace
    col1 = ns(
        name='deepfillv1', metadata=ns(data={'Training Data': 'places365'}))
    col2 = ns(name='srgan', metadata=ns(data={'Training Data': 'div2k'}))
    m1 = ns(
        name='deepfillv1_places',
        metadata=ns(data={'Epochs': 10}),
        results=[ns(dataset='places365', metrics={'l1': 0.1})],
        paper=None,
        weights='https://example.com/deepfillv1.pth',
        config='configs/deepfillv1.py',
        in_collection='deepfillv1',
    )
    m2 = ns(
        name='srgan_div2k',
        metadata=ns(data={'Batch Size': 16}),
        results=[ns(dataset='div2k', metrics={'psnr': 28.5})],
        paper=None,
        weights='https://example.com/srgan.pth',
        config='configs/srgan.py',
        in_collection='srgan',
    )
    return ns(collections=[col1, col2], models=[m1, m2])


def test_get_model_info_drops_all_nan_columns(monkeypatch):
    """Filtered results must omit columns that are NaN for all matching
    models."""
    _ensure_stub_modules(monkeypatch)
    search_mod = importlib.import_module('mim.commands.search')

    monkeypatch.setattr(search_mod, 'load_metadata',
                        lambda package, local, index_url: _make_metadata())

    df = search_mod.get_model_info('mmedit', models=['deepfillv1'])
    assert list(df.index) == ['deepfillv1_places']
    assert 'div2k/psnr' not in df.columns
    assert 'batch_size' not in df.columns
    assert 'places365/l1' in df.columns
    assert 'epochs' in df.columns
    assert not df.isna().any().any()

    # Explicitly requested shown_fields must remain intact.
    df_shown = search_mod.get_model_info(
        'mmedit', models=['deepfillv1'], shown_fields=['weight', 'psnr'])
    assert 'div2k/psnr' in df_shown.columns
    assert 'weight' in df_shown.columns
