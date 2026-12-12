"""Read public acquisitions into common waveform views and preserve their provenance."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from psd_benchmark import load_public
from psd_features import aligned_features, robust_scale

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/external'
DOMAINS = ('ne213a', 'maedgen', 'clyc')
PULSE_GEOMETRY = (
    (160, 185, 275, 1, 2, 0.05),
    (20, 22, 47, 1, 1, 0.024414),
    (145, 155, 500, -1, 1, 1.),
)


def pulse_keys(waves):
    waves = np.ascontiguousarray(waves, dtype='<f4')
    return np.array([hashlib.blake2b(row, digest_size=16).hexdigest() for row in waves])


def partition(key):
    bucket = int(key[:8], 16) % 100
    return 0 if bucket < 60 else 1 if bucket < 74 else 2 if bucket < 85 else 3


def ne213a_data(include_weak=True):
    filename = 'NE213A_PbBe_2.0MeV_21001'
    prefix = f'PuBe/{filename}/Dataset/{filename}'
    with ZipFile(RAW / 'ej299_benchmark/raw/Datasets.zip') as source:
        with source.open(f'{prefix}_Dataset.txt.txt') as stream:
            waves = np.loadtxt(stream, dtype=np.float32)
        with source.open(f'{prefix}_Dataset_Label.txt.txt') as stream:
            labels = 1 - np.loadtxt(stream, dtype=np.int8)
        author_test = []
        for kind in ('neutron', 'gamma'):
            with source.open(f'PuBe/{filename}/Test/{filename}_{kind}_test.txt') as stream:
                author_test.extend(pulse_keys(np.loadtxt(stream, dtype=np.float32)))
    keys = pulse_keys(waves)
    assert len(waves) == len(labels) == len(set(keys)) == 21001
    assert len(set(author_test)) == 421 and set(author_test).issubset(set(keys))
    split = np.array([partition(key) for key in keys])
    split[np.isin(keys, author_test)] = 3
    known = dict(zip(keys, labels))
    yield waves, labels, split, keys, np.full(len(waves), np.nan), 0
    if not include_weak:
        return
    with ZipFile(RAW / 'ne213a_wang_2024/raw/Dataset.zip') as source:
        for kind, label in (('neutron', 1), ('gamma', 0)):
            with source.open(f'Dataset/NPY/NE213A_2Mev/{kind}_2Mev.npy') as stream:
                all_waves = np.load(stream, allow_pickle=False).T
            all_keys = pulse_keys(all_waves)
            assert len(set(all_keys)) == len(all_keys)
            overlap = [key for key in all_keys if key in known]
            assert all(known[key] == label for key in overlap)
            keep = ~np.isin(all_keys, keys)
            assert keep.sum() == (39980 if label == 1 else 1334)
            yield (all_waves[keep], np.full(keep.sum(), label), np.full(keep.sum(), -1),
                   all_keys[keep], np.full(keep.sum(), np.nan), 0)


def maedgen_data():
    waves, groups, labels, _, _ = load_public()
    split = np.array([0 if group < 'block04' else 1 if group < 'block06' else
                      2 if group < 'block08' else 3 for group in groups])
    yield waves, labels, split, pulse_keys(waves), np.full(len(waves), np.nan), 1


def clyc_data():
    cols = [str(i) for i in range(3001)]
    for name, label in (('neutron', 1), ('gamma', 0)):
        path = RAW / f'clyc_morales_2023/raw/{name}.csv'
        for frame in pd.read_csv(path, chunksize=800, usecols=[*cols, 'Energy']):
            waves = frame[cols].to_numpy(np.float32)
            keys = pulse_keys(waves)
            split = np.array([partition(key) for key in keys])
            yield waves, np.full(len(waves), label), split, keys, frame.Energy.to_numpy(), 2


def representations(waves, domain=None, *, geometry=None):
    if geometry is None:
        geometry = PULSE_GEOMETRY[domain]
    baseline_end, search_start, search_end, polarity, stride, adc_floor = geometry
    pedestal = np.median(waves[:, :baseline_end], axis=1)
    noise = np.maximum(robust_scale(waves[:, :baseline_end]), adc_floor)
    oriented = polarity * (waves - pedestal[:, None])
    region = oriented[:, search_start:search_end]
    peak = search_start + uniform_filter1d(region, size=3, axis=1).argmax(axis=1)
    # 2 ns per point for organic detectors and 10 ns for the slower CLYC
    # response. Comparisons across domains are empirical.
    samples = peak[:, None] + stride * np.arange(-10, 160)
    pulse = np.take_along_axis(oriented, samples, axis=1)
    amplitude = pulse[:, 8:15].max(axis=1)
    bundles, _ = aligned_features(pulse, oriented[:, :baseline_end], amplitude, 10, adc_floor)
    scale = np.maximum(amplitude, 3 * noise)
    shape = pulse / scale[:, None]
    q = pulse.sum(axis=1)
    features = {'shape': bundles['shape'], 'shape_fft': bundles['shape_fft'],
                'full': np.column_stack((bundles['full'], np.log1p(scale / noise))),
                'noise': np.column_stack((bundles['noise'], np.log(noise))),
                'scale': np.column_stack((np.log1p(np.maximum(q, 0)), np.log1p(scale / noise))),
                'wave': np.stack((shape, np.diff(shape, prepend=shape[:, :1], axis=1)), axis=1)}
    cc = []
    for end in (40, 72, 128, 160):
        total = pulse[:, :10 + end].sum(axis=1)
        floor = 3 * noise * np.sqrt(10 + end)
        for start in (4, 8, 12, 18, 26, 36):
            cc.append(pulse[:, 10 + start:10 + end].sum(axis=1) / np.maximum(total, floor))
    return features | {'cc': np.column_stack(cc), 'charge': q, 'snr': scale / noise}


def prepare(output):
    parts = []
    for loader in (ne213a_data, maedgen_data, clyc_data):
        for waves, labels, split, keys, energy, domain in loader():
            for start in range(0, len(waves), 768):
                stop = slice(start, start + 768)
                record = representations(waves[stop], domain)
                record = {name: value.astype(np.float32) for name, value in record.items()}
                parts.append(record | {'y': labels[stop], 'split': split[stop], 'key': keys[stop],
                                       'energy': energy[stop], 'domain': np.full(len(keys[stop]), domain)})
        print(loader.__name__, sum(len(part['y']) for part in parts), flush=True)
    merged = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    assert len(merged['key']) == len(set(merged['key'])) == 105318
    assert all(np.isfinite(x).all() for name, x in merged.items() if name not in ('key', 'energy'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as file:
        np.savez(file, **merged)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output)
