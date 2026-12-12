"""Fit CatBoost to PSD pseudo-labels on measured pulses; not particle truth."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.fft import dct
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parents[1]
out = root / 'experiments/results'
out.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(root / 'data/measured/DataR_CH1_run136_6.csv', sep=';', header=None, skiprows=1)
x = raw.iloc[:, 6:].to_numpy(float)
pulse = np.median(x[:, :80], axis=1)[:, None] - x
peak = pulse.argmax(axis=1)
amp = pulse.max(axis=1)
positive = np.maximum(pulse, 0)
qtotal = np.array([p[max(0, k-5):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
qtail = np.array([p[min(len(p), k+10):min(len(p), k+250)].sum() for p, k in zip(positive, peak)])
psd = qtail / np.maximum(qtotal, 1e-12)
valid = np.flatnonzero(amp < 14000)
dev, test = train_test_split(valid, test_size=.25, random_state=42)
train, val = train_test_split(dev, test_size=1/3, random_state=17)
threshold = np.quantile(amp[train], .25)
teacher = GaussianMixture(n_components=2, n_init=30, random_state=42).fit(psd[train, None])
order = np.argsort(teacher.means_.ravel())
labels = teacher.predict_proba(psd[:, None])[:, order].argmax(axis=1)
aligned = np.zeros((len(x), 160))
for i, k in enumerate(peak):
    indices = np.arange(k-20, k+140)
    mask = (indices >= 0) & (indices < x.shape[1])
    aligned[i, mask] = pulse[i, indices[mask]] / max(amp[i], 1e-9)
feature_sets = {'wave': aligned[:, ::2], 'dct': dct(aligned, axis=1, norm='ortho')[:, :50],
                'fft': np.abs(np.fft.rfft(aligned, axis=1))[:, :50]}
feature_sets['combined'] = np.concatenate(list(feature_sets.values()), axis=1)
rows, best = [], None
for name, features in feature_sets.items():
    for depth in (4, 6):
        model = CatBoostClassifier(iterations=1500, depth=depth, learning_rate=.03, verbose=False,
                                   thread_count=-1, allow_writing_files=False, random_seed=42)
        model.fit(features[train], labels[train])
        prediction = model.predict(features[val]).ravel().astype(int)
        low = amp[val] <= threshold
        score = f1_score(labels[val][low], prediction[low], average='macro')
        rows.append({'features': name, 'depth': depth, 'val_low_pseudolabel_macro_f1': score,
                     'val_agreement': accuracy_score(labels[val], prediction)})
        pd.DataFrame(rows).to_csv(out / 'real_catboost_validation.csv', index=False)
        print(json.dumps(rows[-1]), flush=True)
        if best is None or score > best[0]: best = (score, name, depth, model)
_, name, depth, model = best
# Do not refit teacher: labels are fixed by the model fitted on train only.
model.fit(feature_sets[name][dev], labels[dev])
prediction = model.predict(feature_sets[name][test]).ravel().astype(int)
low = amp[test] <= threshold
result = {'description': 'Agreement with PSD teacher, not ground-truth particle classification',
          'features': name, 'depth': depth, 'test_n': len(test), 'test_low_n': int(low.sum()),
          'test_agreement': accuracy_score(labels[test], prediction),
          'test_low_agreement': accuracy_score(labels[test][low], prediction[low]),
          'test_low_pseudolabel_macro_f1': f1_score(labels[test][low], prediction[low], average='macro')}
(out / 'real_catboost_pseudolabel_agreement.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
