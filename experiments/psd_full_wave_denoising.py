"""Test a convolutional denoising autoencoder on the original pooled PSD split."""

import argparse
from copy import copy
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from psd_full_wave_ae import SAMPLES, WIDTH, align_to_feature_cache, comparison, learn_embedding, load_search, sha256
from psd_pooled_data import DOMAINS, PULSE_GEOMETRY
from psd_pooled_search import paired_intervals, write_report


class ConvAutoencoder(nn.Module):
    def __init__(self, latent, *, width=WIDTH):
        super().__init__()
        if width % 64:
            raise ValueError('Padded signal length must be a multiple of 64')
        reduced = width // 64
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 12, 12, stride=4, padding=4), nn.GELU(),
            nn.Conv1d(12, 24, 8, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(24, 32, 8, stride=4, padding=2), nn.GELU(),
            nn.Flatten(), nn.Linear(32 * reduced, 192), nn.GELU(), nn.Linear(192, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 192), nn.GELU(), nn.Linear(192, 32 * reduced), nn.GELU(),
            nn.Unflatten(1, (32, reduced)),
            nn.ConvTranspose1d(32, 24, 8, stride=4, padding=2), nn.GELU(),
            nn.ConvTranspose1d(24, 12, 8, stride=4, padding=2), nn.GELU(),
            nn.ConvTranspose1d(12, 1, 12, stride=4, padding=4),
        )

    def forward(self, waveform):
        code = self.encoder(waveform[:, None, :])
        return code, self.decoder(code).squeeze(1)


class PretriggerNoise:
    def __init__(self, signals, detector, train, seed, multiplier=1., *, domains=DOMAINS,
                 samples=SAMPLES, geometry=PULSE_GEOMETRY):
        self.detector = detector
        self.samples = samples
        self.width = signals.shape[1]
        self.rng = np.random.default_rng(seed)
        self.donor_row = np.full(len(signals), -1)
        self.banks = []
        self.rms = np.zeros(len(signals), dtype=np.float32)
        self.detail = {}
        for d, (name, pulse_geometry, length) in enumerate(zip(domains, geometry, samples, strict=True)):
            rows = train[detector[train] == d]
            pretrigger = signals[rows, :pulse_geometry[0]]
            pretrigger -= pretrigger.mean(axis=1, keepdims=True)
            rms = np.sqrt(np.mean(pretrigger ** 2, axis=1))
            keep = rms > 0
            self.rms[rows] = multiplier * rms
            bank = pretrigger[keep] / rms[keep, None]
            if len(bank) < 2:
                raise ValueError(f'Need two nonconstant training pretriggers for {name}')
            self.donor_row[rows[keep]] = np.arange(len(bank))
            self.banks.append(bank)
            self.detail[name] = dict(train_records=len(rows), donors=len(bank), pretrigger_samples=pulse_geometry[0],
                                     signal_samples=length, median_noise_rms=float(np.median(rms)))

    def __call__(self, rows):
        noise = np.zeros((len(rows), self.width), dtype=np.float32)
        for d, (bank, length) in enumerate(zip(self.banks, self.samples)):
            # A record with zero measured RMS receives zero additional noise.
            targets = np.flatnonzero((self.detector[rows] == d) & (self.rms[rows] > 0))
            if not len(targets):
                continue
            records = rows[targets]
            block = bank.shape[1]
            overlap = block // 4
            hop = block - overlap
            n_blocks = (length + 2 * hop - 2) // hop
            donors = self.rng.integers(len(bank) - 1, size=(len(records), n_blocks))
            donors += donors >= self.donor_row[records, None]
            angle = np.linspace(0, np.pi / 2, overlap + 2, dtype=np.float32)[1:-1]
            taper_in, taper_out = np.sin(angle), np.cos(angle)
            joined = np.zeros((len(records), (n_blocks - 1) * hop + block), dtype=np.float32)
            for i in range(n_blocks):
                start = i * hop
                piece = bank[donors[:, i]]
                if i > 0:
                    piece[:, :overlap] *= taper_in
                if i < n_blocks - 1:
                    piece[:, -overlap:] *= taper_out
                joined[:, start:start + block] += piece
            offsets = self.rng.integers(hop, size=(len(records), 1))
            trace = np.take_along_axis(joined, offsets + np.arange(length), axis=1)
            noise[targets, :length] = trace * self.rms[records, None]
        return torch.from_numpy(noise)


def run(args):
    cache = args.waves.parent / (args.out.stem + '_codes.npz')
    for path in (args.out, cache):
        if path.exists():
            raise FileExistsError(path)

    start = perf_counter()
    with np.load(args.waves, allow_pickle=False) as waves:
        align_to_feature_cache(args.features, waves)
        part, detector, peak, keys = (waves[name] for name in ('split', 'detector', 'peak', 'key'))
        signals = waves['signals']
    train = np.flatnonzero(part == 0)
    noise = PretriggerNoise(signals, detector, train, args.seed + 1, args.noise_scale)
    print(f'Pretrigger noise banks: {noise.detail}', flush=True)
    codes, errors, loss, config = learn_embedding(
        signals, detector, peak, train, np.flatnonzero(part >= 0), args.latent, args.tail_weight, args,
        model_factory=ConvAutoencoder, augment=noise,
    )
    del signals
    search_args = copy(args)
    if args.lightgbm_seed is not None:
        search_args.seed = args.lightgbm_seed
    config.update(architecture='conv1d', input_padding=WIDTH, extra_noise_rms_multiplier=args.noise_scale,
                  lightgbm_seed=search_args.seed)
    if not np.isfinite(codes).all() or not np.isfinite(errors).all():
        raise ValueError('Nonfinite embeddings or reconstruction error')
    with cache.open('xb') as stored:
        np.savez(stored, codes=codes, key=keys)

    search = load_search(search_args)
    result = dict(features_sha256=sha256(args.features), config=config, pretrigger_noise=noise.detail,
                  epochs_train_loss=loss, embedding_file=cache.name, reconstruction_validation={},
                  validation={}, test={})
    for d, name in enumerate(DOMAINS):
        rows = search.validation[search.low[search.validation] & (detector[search.validation] == d)]
        result['reconstruction_validation'][name] = dict(n=len(rows), mse=float(errors[rows, 0].mean()),
                                                        tail_mse=float(errors[rows, 1].mean()))
    if args.validation_only:
        name = 'features+embedding'
        result['validation'][name] = comparison(search, name, codes)
        print(f'{name}: validation {result["validation"][name]["selection_objective"]:.5f}', flush=True)
        result.update(total_seconds=round(perf_counter() - start, 2), finished=True)
        write_report(args.out, result)
        return

    predictions = {}
    for name in ('features', 'features+embedding'):
        result['validation'][name] = comparison(search, name, codes)
        result['test'][name] = comparison(search, name, codes, test=True, predictions=predictions)
        print(f'{name}: validation {result["validation"][name]["selection_objective"]:.5f}, '
              f'test {result["test"][name]["selection_objective"]:.5f}', flush=True)
    result['low_fpr95_difference_vs_features_event_bootstrap'] = paired_intervals(
        search, {'cc': predictions['features'], 'features+embedding': predictions['features+embedding']},
        'features+embedding',
    )
    result.update(total_seconds=round(perf_counter() - start, 2), finished=True)
    write_report(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--waves', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--latent', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--noise-scale', type=float, default=1.)
    parser.add_argument('--tail-weight', type=float, default=1.)
    parser.add_argument('--lightgbm-seed', type=int)
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    if min(args.latent, args.epochs, args.batch, args.threads) < 1:
        parser.error('--latent, --epochs, --batch and --threads must be positive')
    if not isfinite(args.noise_scale) or args.noise_scale <= 0 or not isfinite(args.tail_weight) or args.tail_weight < 1:
        parser.error('--noise-scale must be positive and --tail-weight must be at least one')
    run(args)
