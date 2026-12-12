"""Reproduce the existing PSD baseline and inspect the low-amplitude slice."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

root = Path(__file__).resolve().parents[1]
out = root / 'experiments' / 'results'
out.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(root / 'data' / 'measured' / 'DataR_CH1_run136_6.csv', sep=';', header=None, skiprows=1)
x = raw.iloc[:, 6:].to_numpy(dtype=float)
pulse = np.median(x[:, :80], axis=1)[:, None] - x
peak = pulse.argmax(axis=1)
amp = pulse.max(axis=1)
positive = np.maximum(pulse, 0)
total = np.array([p[max(0, k-5):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
tail = np.array([p[min(len(p), k+10):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
psd = tail / np.maximum(total, 1e-12)
valid = (amp < 14000) & np.isfinite(psd)
model = GaussianMixture(n_components=2, n_init=30, random_state=42).fit(psd[valid, None])
order = np.argsort(model.means_.ravel())
means = model.means_.ravel()[order]
std = np.sqrt(model.covariances_.ravel()[order])
posterior = model.predict_proba(psd[:, None])[:, order]
labels = np.argmax(posterior, axis=1)
threshold = float(np.quantile(amp[valid], .25))
low = valid & (amp <= threshold)
def describe(mask):
    return {'n': int(mask.sum()), 'median_amplitude': float(np.median(amp[mask])),
            'uncertain_posterior_below_0_8_fraction': float(np.mean(posterior[mask].max(axis=1) < .8)),
            'class_counts': np.bincount(labels[mask], minlength=2).tolist()}
result = {'source': 'DataR_CH1_run136_6.csv', 'valid': int(valid.sum()), 'saturated_excluded': int((~valid).sum()),
          'fom_global_gmm': float((means[1]-means[0])/(2.355*sum(std))),
          'means': means.tolist(), 'std': std.tolist(), 'low_amplitude_q25': threshold,
          'global': describe(valid), 'low_amplitude': describe(low),
          'caution': 'GMM posterior and FOM describe this fitted mixture, not measured classification accuracy; no independent particle labels.'}
(out / 'measured_baseline.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
pd.DataFrame({'source_row': np.arange(len(x)), 'amplitude': amp, 'psd': psd, 'valid': valid, 'low_amplitude': low,
              'pseudo_label_fast_slow': np.where(valid, labels, -1), 'posterior_confidence': posterior.max(axis=1)}).to_csv(out / 'measured_pseudolabels.csv', index=False)
print(json.dumps(result, ensure_ascii=False, indent=2))
