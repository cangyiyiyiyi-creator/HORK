import argparse
import json
import torch

from common import (
    CORRECTOR_ARMS, HERE, SEEDS, freeze_sources, verify_freeze,
)
from data import build_seed_cache
from report import build as build_dev_report, freeze_selected
from selftest import main as selftest
from train import run_backbone, run_continue, run_corrector, run_strong


ARCHIVED_SEED0 = ('satellite_coarse', 'cams_fit', 'climate_fit',
                  'cams_hidden', 'climate_hidden')


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stage_backbones():
    for seed in SEEDS:
        print(json.dumps({'stage': 'backbone', 'seed': seed}), flush=True)
        run_backbone(seed)
        empty_cache()


def stage_caches():
    for seed in SEEDS:
        print(json.dumps({'stage': 'cache', 'seed': seed}), flush=True)
        build_seed_cache(seed)
        empty_cache()


def stage_strong():
    for seed in SEEDS:
        print(json.dumps({'stage': 'strong', 'seed': seed}), flush=True)
        run_strong(seed)
        empty_cache()


def stage_continue():
    for seed in SEEDS:
        print(json.dumps({'stage': 'continue', 'seed': seed}), flush=True)
        run_continue(seed)
        empty_cache()


def stage_seed0_wrappers():
    for arm in ARCHIVED_SEED0:
        print(json.dumps({'stage': 'seed0_wrapper', 'arm': arm}), flush=True)
        run_corrector(0, arm)
    empty_cache()


def stage_correctors():
    for seed in SEEDS:
        for arm in CORRECTOR_ARMS:
            print(json.dumps({'stage': 'corrector', 'seed': seed, 'arm': arm}), flush=True)
            run_corrector(seed, arm)
            empty_cache()


def main(stage):
    if stage == 'freeze':
        freeze_sources()
        print(json.dumps({'freeze': str(HERE / 'FREEZE.json')}), flush=True)
        return
    if stage == 'all':
        if not (HERE / 'FREEZE.json').exists():
            freeze_sources()
        verify_freeze()
        stage_backbones()
        stage_caches()
        stage_strong()
        stage_continue()
        stage_seed0_wrappers()
        selftest()
        stage_correctors()
        build_dev_report()
        freeze_selected()
        return
    verify_freeze()
    if stage == 'backbone':
        stage_backbones()
    elif stage == 'cache':
        stage_caches()
    elif stage == 'strong':
        stage_strong()
    elif stage == 'continue':
        stage_continue()
    elif stage == 'seed0-wrappers':
        stage_seed0_wrappers()
    elif stage == 'selftest':
        selftest()
    elif stage == 'correctors':
        stage_correctors()
    elif stage == 'dev':
        build_dev_report()
    elif stage == 'freeze-selected':
        freeze_selected()
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='all',
                        choices=('all', 'freeze', 'backbone', 'cache', 'strong',
                                 'continue', 'seed0-wrappers', 'selftest',
                                 'correctors', 'dev', 'freeze-selected'))
    args = parser.parse_args()
    main(args.stage)
