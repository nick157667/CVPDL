"""Dataset registry: builds the evaluation dataset specified by name."""

from .coco import build as build_coco
from .lvis import build as build_lvis
from .pascal_part import build as build_pascal_part
from .isic import build as build_isic
from .lung import build as build_lung
from .paco_part import build as build_paco_part
from .suim import build as build_suim
from .isaid import build as build_isaid
from .permis import build as build_permis
from .spair import build as build_spair
from .extra import build_pascal5i, build_fss1000, build_deepglobe, build_perseg, build_kvasir

_BUILDERS = {
    'coco': build_coco,
    'lvis': build_lvis,
    'pascal_part': build_pascal_part,
    'paco_part': build_paco_part,
    'isic': build_isic,
    'lung': build_lung,
    'suim': build_suim,
    'isaid': build_isaid,
    'permis': build_permis,
    'spair': build_spair,
    # extra benchmarks not used in the paper (datasets/extra.py)
    'pascal5i': build_pascal5i,
    'fss1000': build_fss1000,
    'deepglobe': build_deepglobe,
    'perseg': build_perseg,
    'kvasir': build_kvasir,
}


def build_dataset(dataset: str, args: object):
    if dataset not in _BUILDERS:
        raise ValueError(f'Unknown dataset: {dataset}. '
                         f'Supported: {list(_BUILDERS.keys())}')
    return _BUILDERS[dataset](args)
