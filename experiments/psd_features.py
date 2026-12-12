"""Per-event waveform representations for pulse-shape experiments."""

import numpy as np
from scipy.fft import dct
from scipy.ndimage import uniform_filter1d
from scipy.stats import kurtosis, skew


def robust_scale(values):
    center = np.median(values, axis=1, keepdims=True)
    return 1.4826 * np.median(np.abs(values - center), axis=1)


def autoregression(values, order, ridge=0.01):
    """Fit a small regularized AR model separately to each waveform window."""
    rows = np.lib.stride_tricks.sliding_window_view(values, order + 1, axis=1)
    design, target = rows[..., :-1], rows[..., -1]
    transposed = np.swapaxes(design, 1, 2)
    gram = transposed @ design
    scale = np.maximum(np.trace(gram, axis1=1, axis2=2) / order, 1e-12)
    regularized = gram + ridge * scale[:, None, None] * np.eye(order)
    coefficients = np.linalg.solve(regularized, transposed @ target[..., None])
    residual = target - (design @ coefficients)[..., 0]
    return np.column_stack((coefficients[..., 0], np.mean(residual ** 2, axis=1)))


def pulse_views(waveforms, pretrigger, peak_search, pre, post, polarity):
    """Align each pulse using a smoothed peak and keep the original ADC values."""
    baseline = waveforms[:, :pretrigger]
    median = np.median(baseline, axis=1)
    pulse = polarity * (waveforms - median[:, None])
    smoothed = uniform_filter1d(pulse, size=3, axis=1)
    peak = pretrigger + np.argmax(smoothed[:, pretrigger:pretrigger + peak_search], axis=1)
    offsets = np.arange(-pre, post)
    locations = peak[:, None] + offsets
    present = (locations >= 0) & (locations < pulse.shape[1])
    aligned = np.take_along_axis(pulse, locations.clip(0, pulse.shape[1] - 1), axis=1)
    aligned = np.where(present, aligned, 0.)
    return aligned, baseline, present.all(axis=1), smoothed[np.arange(len(peak)), peak]


def make_features(waveforms, pretrigger=80, peak_search=48, pre=12, post=160,
                  polarity=-1, noise_floor=1.):
    aligned, baseline, complete, amplitude = pulse_views(
        waveforms, pretrigger, peak_search, pre, post, polarity
    )
    bundles, physical = aligned_features(aligned, baseline, amplitude, pre, noise_floor)
    return bundles, complete & (amplitude > 0), physical


def aligned_features(aligned, baseline, amplitude, pre, noise_floor):
    pretrigger = baseline.shape[1]
    post = aligned.shape[1] - pre
    noise = robust_scale(baseline)
    noise_safe = np.maximum(noise, noise_floor)
    amplitude_safe = np.maximum(amplitude, 3 * noise_safe)
    shape = aligned / amplitude_safe[:, None]
    positive = np.maximum(aligned, 0)
    charge = positive.sum(axis=1)
    signed_charge = aligned.sum(axis=1)
    charge_safe = np.maximum(charge, noise_safe * np.sqrt(aligned.shape[1]))
    charge_view = aligned / charge_safe[:, None]
    snr_view = aligned / noise_safe[:, None]
    physical = {
        'amplitude': amplitude,
        'positive_charge': charge,
        'signed_charge': signed_charge,
        'peak_over_noise': amplitude / noise_safe,
        'charge_over_white_noise': signed_charge / (noise_safe * np.sqrt(aligned.shape[1])),
        'charge_width': charge / amplitude_safe,
    }
    time = np.arange(-pre, post)
    weighted_time = (positive @ time) / charge_safe
    physical['charge_mean_time'] = weighted_time
    physical['charge_time_variance'] = (
        positive * (time - weighted_time[:, None]) ** 2
    ).sum(axis=1) / charge_safe
    cumulative = np.cumsum(positive, axis=1)
    for fraction in (0.1, 0.25, 0.5, 0.75, 0.9):
        physical[f'charge_time_{fraction}'] = (
            np.argmax(cumulative >= fraction * charge[:, None], axis=1) - pre
        )

    # The offset is a sample count. Any physical time comparison needs sample rate.
    tail_offsets = sorted({min(post - 2, start) for start in (4, 8, 10, 16, 24, 40, 64)})
    for start in tail_offsets:
        physical[f'tail_ratio_{start}'] = positive[:, pre + start:].sum(axis=1) / charge_safe
        physical[f'cc_{start}'] = positive[:, pre + start:].sum(axis=1) / np.maximum(charge, 1e-12)

    window_features = {}
    for window_id, indices in enumerate(np.array_split(np.arange(pre, pre + post), 5)):
        window = shape[:, indices]
        differences = np.diff(window, axis=1)
        spread = window.var(axis=1)
        variable = spread > 1e-12
        skewness = np.zeros(len(window))
        excess = np.zeros(len(window))
        skewness[variable] = skew(window[variable], axis=1, bias=False)
        excess[variable] = kurtosis(window[variable], axis=1, fisher=True, bias=False)
        window_features.update({
            f'w{window_id}_mean': window.mean(axis=1),
            f'w{window_id}_variance': spread,
            f'w{window_id}_mad': robust_scale(window),
            f'w{window_id}_skew': skewness,
            f'w{window_id}_excess': excess,
            f'w{window_id}_median': np.median(window, axis=1),
            f'w{window_id}_roughness': np.mean(differences ** 2, axis=1),
            f'w{window_id}_slope': (
                window[:, -1] - window[:, 0]
            ) / (window.shape[1] - 1),
            f'w{window_id}_above_half': (window >= .5).mean(axis=1),
        })

    centered_baseline = baseline - np.median(baseline, axis=1, keepdims=True)
    delta_baseline = np.diff(baseline, axis=1)
    baseline_ar = autoregression(centered_baseline / noise_safe[:, None], 4)
    tail = shape[:, pre + min(10, post // 4):]
    tail_ar = np.concatenate(
        [autoregression(tail - tail.mean(axis=1, keepdims=True), order)
         for order in (2, 4, 8)],
        axis=1,
    )
    noise_features = np.column_stack((
        noise, centered_baseline.std(axis=1), robust_scale(delta_baseline) / np.sqrt(2),
        np.ptp(baseline, axis=1), np.mean(delta_baseline ** 2, axis=1),
        np.median(baseline[:, -pretrigger // 3:], axis=1) -
        np.median(baseline[:, :pretrigger // 3], axis=1), baseline_ar,
    ))

    spectrum = np.abs(np.fft.rfft(charge_view, axis=1))
    windowed = np.fft.rfft(shape * np.hanning(shape.shape[1]), axis=1)
    power = np.abs(windowed[:, 1:]) ** 2
    probabilities = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    bands = [band.sum(axis=1) for band in np.array_split(probabilities, 8, axis=1)]
    entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=1)
    spectral = np.column_stack((
        spectrum[:, :33], np.abs(windowed[:, 1:33]), np.abs(windowed.real[:, 1:33]) +
        np.abs(windowed.imag[:, 1:33]), dct(shape, axis=1, norm='ortho')[:, :32],
        *bands, entropy,
    ))

    def matrix(mapping):
        return np.column_stack(list(mapping.values()))

    scale_features = {'amplitude', 'positive_charge', 'signed_charge',
                      'peak_over_noise', 'charge_over_white_noise'}
    shape_features = matrix({key: value for key, value in physical.items()
                             if key not in scale_features and not key.startswith('cc_')})
    shape_features = np.column_stack((shape_features, matrix(window_features)))
    tabular = np.column_stack((shape_features, matrix({key: value for key, value in physical.items()
                                                     if key in scale_features})))
    bundles = {
        'psd': matrix({key: value for key, value in physical.items() if key.startswith('tail_ratio_')}),
        'shape': shape_features,
        'noise': noise_features,
        'fft': spectral,
        'ar': tail_ar,
        'shape_fft': np.column_stack((shape_features, spectral)),
        'full': np.column_stack((tabular, spectral, tail_ar, noise_features)),
        'wave': shape[:, ::2],
        'wave_snr': snr_view[:, ::2],
        'wave_multi': np.stack((shape, charge_view, np.arcsinh(snr_view / 5),
                                np.diff(shape, prepend=shape[:, :1], axis=1)), axis=1),
    }
    return bundles, physical
