"""Grouped, held-out evaluation of the week 8 labelled pulse dataset."""
from pathlib import Path
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.fft import dct
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'results'
OUT.mkdir(parents=True, exist_ok=True)
source = next((ROOT / 'data' / 'unverified').glob('*8*Данные для семинара.csv'))
df = pd.read_csv(source, sep=r'\s+')
x = df.iloc[:, :500].to_numpy(dtype=float)
y = df['label'].to_numpy()
groups, uniques = pd.factorize(pd.util.hash_pandas_object(df.iloc[:, :500], index=False))
for group in np.unique(groups):
    if len(np.unique(y[groups == group])) != 1:
        raise ValueError('Identical waveform has conflicting labels')

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
dev, test = next(outer.split(x, y, groups))
inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=17)
tr_rel, val_rel = next(inner.split(x[dev], y[dev], groups[dev]))
train, val = dev[tr_rel], dev[val_rel]
assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))

centered = x - np.median(x[:, :50], axis=1, keepdims=True)
amp = centered.max(axis=1)
threshold = float(np.quantile(amp[train], .25))
low = amp <= threshold
norm = centered / np.maximum(amp[:, None], 1e-8)
fft = np.abs(np.fft.rfft(norm, axis=1))[:, :65]
cosine = dct(norm, axis=1, norm='ortho')[:, :65]
features = {
    'wave': norm[:, ::5],
    'dct': cosine,
    'fft': fft,
    'combined': np.concatenate([norm[:, ::5], cosine, fft], axis=1),
}

def metrics(indices, pred):
    mask = low[indices]
    return {'n': len(indices), 'n_low': int(mask.sum()),
            'accuracy': accuracy_score(y[indices], pred),
            'macro_f1': f1_score(y[indices], pred, average='macro'),
            'balanced_accuracy': balanced_accuracy_score(y[indices], pred),
            'low_accuracy': accuracy_score(y[indices][mask], pred[mask]),
            'low_macro_f1': f1_score(y[indices][mask], pred[mask], average='macro'),
            'low_balanced_accuracy': balanced_accuracy_score(y[indices][mask], pred[mask])}

models = [('majority', 'wave', DummyClassifier(strategy='most_frequent'))]
for rep in features:
    models.append(('logistic', rep, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1))))
    for c in (0.1, 1, 10, 100):
        models.append((f'rbf_svm_C{c}', rep, make_pipeline(StandardScaler(), SVC(C=c, gamma='scale'))))
try:
    from catboost import CatBoostClassifier
    for rep in ('dct', 'combined'):
        for depth in (4, 6):
            models.append((f'catboost_depth{depth}', rep, CatBoostClassifier(iterations=1600, learning_rate=.03, depth=depth, verbose=False, thread_count=-1, allow_writing_files=False, random_seed=42)))
except ImportError:
    print('CatBoost unavailable; skipping', flush=True)

rows = []
best = None
for name, rep, model in models:
    start = time.time()
    model.fit(features[rep][train], y[train])
    pred = np.asarray(model.predict(features[rep][val])).ravel()
    m = metrics(val, pred)
    row = {'model': name, 'features': rep, 'seconds': time.time()-start, **m}
    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'validation.csv', index=False)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if best is None or m['low_macro_f1'] > best[0]:
        best = (m['low_macro_f1'], name, rep, model)

# Refit chosen model on the full development set; evaluate the untouched test once.
_, name, rep, model = best
model.fit(features[rep][dev], y[dev])
pred = np.asarray(model.predict(features[rep][test])).ravel()
result = {'source': source.name, 'description': 'labels provided in teaching dataset; physical provenance unverified',
          'split': {'train': len(train), 'validation': len(val), 'test': len(test), 'unique_waveforms': len(uniques)},
          'energy_proxy': 'max amplitude after subtracting median of first 50 samples; not calibrated energy',
          'low_threshold_train_q25': threshold, 'selected_model': name, 'features': rep,
          'test_metrics': metrics(test, pred), 'confusion_matrix_labels': sorted(np.unique(y).tolist()),
          'test_confusion': confusion_matrix(y[test], pred).tolist(),
          'test_low_confusion': confusion_matrix(y[test][low[test]], pred[low[test]], labels=sorted(np.unique(y))).tolist()}
(OUT / 'test.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
pd.DataFrame({'source_row': test, 'label': y[test], 'prediction': pred, 'amplitude': amp[test], 'low': low[test]}).to_csv(OUT / 'test_predictions.csv', index=False)
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
