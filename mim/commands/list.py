# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import os.path as osp
from email.parser import FeedParser
from typing import Iterator, List, Optional, Tuple

import click
from tabulate import tabulate

try:
    import pkg_resources
except (ImportError, AttributeError):
    pkg_resources = None  # type: ignore

try:
    import importlib.metadata as importlib_metadata
except ImportError:  # pragma: no cover
    import importlib_metadata  # type: ignore


@click.command('list')
@click.option(
    '--all',
    is_flag=True,
    help='List packages of OpenMMLab projects or all the packages in the '
    'python environment.')
def cli(all: bool = True) -> None:
    """List packages.

    \b
    Example:
        > mim list
        > mim list --all
    """
    table_header = ['Package', 'Version', 'Source']
    table_data = list_package(all=all)
    click.echo(tabulate(table_data, headers=table_header, tablefmt='simple'))


def _iter_distributions(
) -> Iterator[Tuple[str, str, str, Optional[str], Optional[str]]]:
    """Yield installed distribution metadata from pkg_resources or stdlib."""
    if pkg_resources is not None:
        # refresh the pkg_resources
        # more datails at https://github.com/pypa/setuptools/issues/373
        importlib.reload(pkg_resources)
        for pkg in pkg_resources.working_set:
            top_level = (
                pkg.get_metadata('top_level.txt')
                if pkg.has_metadata('top_level.txt') else None)
            metadata = (
                pkg.get_metadata('METADATA')
                if pkg.has_metadata('METADATA') else None)
            yield (pkg.project_name, pkg.version, pkg.location, top_level,
                   metadata)
    else:
        importlib.invalidate_caches()
        for dist in importlib_metadata.distributions():
            pkg_name = dist.metadata.get('Name')
            if not pkg_name:
                continue
            yield (pkg_name, dist.version, str(dist.locate_file('')),
                   dist.read_text('top_level.txt'), dist.read_text('METADATA'))


def list_package(all: bool = False) -> List[Tuple[str, ...]]:
    """List packages.

    List packages of OpenMMLab projects or all the packages in the python
    environment.

    Args:
        all (bool): List all installed packages. If all is False, it just lists
            the packages installed by mim. Default: False.
    """
    pkgs_info: List[Tuple[str, ...]] = []
    for pkg_name, pkg_version, location, top_level, metadata in (
            _iter_distributions()):
        if all:
            pkgs_info.append((pkg_name, pkg_version))
        else:
            installed_path = osp.join(location, pkg_name)
            if not osp.exists(installed_path):
                module_name = None
                if top_level:
                    module_name = top_level.splitlines()[0].strip()
                if module_name:
                    installed_path = osp.join(location, module_name)
                else:
                    continue

            home_page: Optional[str] = location
            if metadata is not None:
                feed_parser = FeedParser()
                feed_parser.feed(metadata)
                home_page = feed_parser.close().get('home-page')

            if pkg_name.startswith('mmcv') or pkg_name == 'mmengine':
                pkgs_info.append((pkg_name, pkg_version, home_page or ''))
                continue

            possible_metadata_paths = [
                osp.join(installed_path, '.mim', 'model-index.yml'),
                osp.join(installed_path, 'model-index.yml'),
                osp.join(installed_path, '.mim', 'model_zoo.yml'),
                osp.join(installed_path, 'model_zoo.yml')
            ]
            for path in possible_metadata_paths:
                if osp.exists(path):
                    pkgs_info.append((pkg_name, pkg_version, home_page or ''))
                    break

    pkgs_info.sort(key=lambda pkg_info: pkg_info[0])
    return pkgs_info
