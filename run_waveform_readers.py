"""Direct waveform -> existing EEGNet/EEGConformer -> held-out reader class.

This is a fixed-duration sentence-window experiment, not fixation time-warping.
Run from the project so models/model_single_fixation.py is available unchanged.
"""
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from scipy.special import xlogy

from models.model_single_fixation import EEGNet, EEGConformer

ARCHITECTURES = {'EEGNet': EEGNet, 'EEGConformer': EEGConformer}


def prepare_waveforms(data_root, run_dir, cache_dir, frequency_verified=False,
                      channel_order_verified=False, refresh=False):
    if not frequency_verified or not channel_order_verified:
        raise ValueError('Verificare frequenza e ordine dei canali prima dell’estrazione.')
    root, run, cache = map(Path, (data_root, run_dir, cache_dir))
    report = json.loads((run / 'report.json').read_text())
    if report['task'] != 'NR' or report['speed_source'] != 'elapsed':
        raise ValueError('Questo esperimento usa NR e tempi frase; non mescolare task o target.')
    fs = float(report['extraction']['sampling_rate'])
    channels = int(report['extraction']['channels'])
    width = int(round(fs))
    if channels != 105 or width != 500 or fs != 500:
        raise ValueError('Configurazione fissata per questo esperimento: 105 canali, 500 Hz, 1 secondo.')
    original = pd.read_csv(run / 'sentences.csv')
    common = pd.read_csv(run / 'matched_sentences.csv')
    subjects = pd.read_csv(run / 'subjects.csv').Subject.astype(str).sort_values().tolist()
    if len(subjects) < 6 or len(set(subjects)) != len(subjects):
        raise ValueError('Coorte non valida.')
    source_sets = [set(common.loc[common.Subject == name, 'sentence_key']) for name in subjects]
    if not source_sets[0] or not all(keys == source_sets[0] for keys in source_sets):
        raise ValueError('Servono gli stessi testi per tutte le persone.')
    selected = original[original.sentence_key.isin(source_sets[0])].copy()
    paths = {s: root / 'task2 - NR/Matlab files' / f'results{s}_NR.mat' for s in subjects}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('MAT mancanti: ' + ', '.join(missing))
    cache.mkdir(parents=True, exist_ok=True)
    signals, metadata, identities, quality = {}, {}, [], []
    for subject, path in paths.items():
        rows = selected[selected.Subject == subject].sort_values('sentence_idx')
        stat = path.stat()
        identity = {'version': 1, 'path': str(path.resolve()), 'size': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns, 'fs': fs, 'channels': channels, 'samples': width,
                    'csv_sha256': hashlib.sha256(rows.to_json(orient='records').encode()).hexdigest()}
        entry = cache / f'{subject}.npz'
        info = cache / f'{subject}.json'
        if not refresh and entry.is_file() and info.is_file() and json.loads(info.read_text())['identity'] == identity:
            with np.load(entry, allow_pickle=False) as saved:
                signals[subject] = saved['eeg']
            metadata[subject] = json.loads(info.read_text())['rows']
            quality.append(json.loads(info.read_text())['quality'])
            identities.append(identity)
            print(subject, ': cache EEG', signals[subject].shape, flush=True)
            continue
        print(subject, ': lettura MAT...', flush=True)
        mat = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=['sentenceData'])
        sentences = np.atleast_1d(mat['sentenceData']).ravel()
        by_text, row_metadata, rejected = {}, {}, Counter()
        for row in rows.to_dict('records'):
            index = int(row['sentence_idx'])
            if not 0 <= index < len(sentences):
                raise ValueError(f'{subject}: indice fuori MAT.')
            item = sentences[index]
            text = getattr(item, 'content', None)
            key = hashlib.sha256(' '.join(text.split()).encode()).hexdigest() if isinstance(text, str) else None
            if key != row['sentence_key']:
                raise ValueError(f'{subject}/{index}: testo diverso dal CSV.')
            raw = getattr(item, 'rawData', None)
            if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape[0] != channels or raw.shape[1] < width:
                rejected['invalid_shape_or_short'] += 1
                continue
            if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
                rejected['invalid_dtype'] += 1
                continue
            if not np.isclose((raw.shape[1] - 1) / fs * 1000, row['elapsed_time_ms']):
                raise ValueError(f'{subject}/{index}: durata incoerente con CSV, controllare frequenza e file.')
            words = np.atleast_1d(getattr(item, 'word', [])).ravel()
            word_count = sum(isinstance(getattr(w, 'content', None), str) and bool(w.content.strip()) for w in words)
            if word_count != row['word_count']:
                raise ValueError(f'{subject}/{index}: conteggio parole incoerente.')
            window = np.asarray(raw[:, :width], dtype=np.float32)
            if not np.isfinite(window).all() or (window.std(axis=1) > 0).sum() < int(np.ceil(.8 * channels)):
                rejected['nonfinite_or_flat'] += 1
                continue
            by_text.setdefault(key, []).append(window.copy())
            row_metadata.setdefault(key, []).append(row)
        if not by_text:
            raise ValueError(f'{subject}: nessuna finestra valida: {dict(rejected)}')
        keys = sorted(by_text)
        # Repeated presentations of the same text are averaged, not counted as new people.
        signals[subject] = np.stack([np.mean(by_text[key], axis=0) for key in keys]).astype('float32')
        metadata[subject] = [{'sentence_key': key, 'word_count': row_metadata[key][0]['word_count'],
                              'elapsed_time_ms': float(np.mean([r['elapsed_time_ms'] for r in row_metadata[key]]))}
                             for key in keys]
        qc = {'Subject': subject, 'valid_unique_texts': len(keys), 'rejected': dict(rejected)}
        quality.append(qc)
        identities.append(identity)
        np.savez_compressed(entry, eeg=signals[subject])
        info.write_text(json.dumps({'identity': identity, 'rows': metadata[subject], 'quality': qc}, indent=2))
        del item, raw, sentences, mat, by_text
        gc.collect()
    keys = sorted(set.intersection(*(set(r['sentence_key'] for r in metadata[s]) for s in subjects)))
    if len(keys) < 20:
        raise ValueError(f'Solo {len(keys)} testi comuni validi; ne servono almeno 20.')
    profiles = []
    for subject in subjects:
        index = {r['sentence_key']: i for i, r in enumerate(metadata[subject])}
        positions = [index[k] for k in keys]
        signals[subject] = signals[subject][positions]
        selected_rows = [metadata[subject][i] for i in positions]
        words = sum(r['word_count'] for r in selected_rows)
        time_ms = sum(r['elapsed_time_ms'] for r in selected_rows)
        profiles.append({'Subject': subject, 'reading_wpm': 60000 * words / time_ms,
                         'n_sentences': len(keys)})
    return signals, pd.DataFrame(profiles), {'common_keys': keys, 'quality': quality,
                                            'identities': identities, 'sampling_rate': fs}


def fit_channel_scaler(signals, training_subjects):
    count = sum(signals[s].shape[0] * signals[s].shape[2] for s in training_subjects)
    total = sum(signals[s].sum(axis=(0, 2), dtype=np.float64) for s in training_subjects)
    squares = sum(np.square(signals[s], dtype=np.float64).sum(axis=(0, 2)) for s in training_subjects)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    std[std < 1e-12] = 1
    return mean.astype('float32')[None, :, None], std.astype('float32')[None, :, None]


def build_existing_model(name, channels, samples, model_options=None, graph_context=None):
    options = dict(model_options or {})
    if name not in ARCHITECTURES:
        from models.benchmark_registry import make_benchmark_model
        return make_benchmark_model(name, channels, samples, options, graph_context)
    if name == 'EEGNet':
        return EEGNet(num_classes=2, channels=channels, samples=samples, use_adversarial=False, **options)
    return EEGConformer(num_classes=2, channels=channels, time_samples=samples, use_adversarial=False, **options)


class NonSingletonBatches:
    """Keep all windows; merge a last singleton for graph BatchNorm layers."""
    def __init__(self, size, batch_size, generator):
        self.size, self.batch_size, self.generator = size, batch_size, generator

    def __iter__(self):
        order = torch.randperm(self.size, generator=self.generator).tolist()
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self):
        count = (self.size + self.batch_size - 1) // self.batch_size
        return count - int(count > 1 and self.size % self.batch_size == 1)


def train_waveform_loso(signals, profiles, model_name='EEGNet', epochs=10,
                        batch_size=16, seed=42, device=None, output_dir=None,
                        model_options=None, graph_context=None):
    if epochs < 1 or batch_size < 2 or not profiles.Subject.is_unique or len(profiles) < 6:
        raise ValueError('Parametri/coorte non validi.')
    names = profiles.Subject.astype(str).to_numpy()
    speeds = profiles.reading_wpm.to_numpy(float)
    if set(names) != set(signals) or not np.isfinite(speeds).all() or (speeds <= 0).any():
        raise ValueError('EEG e profili comportamentali non corrispondono.')
    shapes = {array.shape for array in signals.values()}
    if len(shapes) != 1 or not all(np.isfinite(x).all() for x in signals.values()):
        raise ValueError('Servono uguale numero di testi/canali/campioni e EEG finito.')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    channels, samples = next(iter(signals.values())).shape[1:]
    rows, history = [], []
    for fold, subject in enumerate(names):
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + fold)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        training = names[names != subject].tolist()
        train_speeds = speeds[names != subject]
        threshold = float(np.median(train_speeds))
        labels = (train_speeds >= threshold).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError('Un fold ha una sola classe.')
        mean, std = fit_channel_scaler(signals, training)
        x = np.concatenate([(signals[s] - mean) / std for s in training]).astype('float32')
        y = np.concatenate([np.full(len(signals[s]), label, dtype=np.int64)
                            for s, label in zip(training, labels)])
        generator = torch.Generator().manual_seed(seed + fold)
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                            batch_sampler=NonSingletonBatches(len(y), batch_size, generator))
        model = build_existing_model(model_name, channels, samples, model_options, graph_context).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        counts = np.bincount(y, minlength=2)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=device))
        print(f'{model_name}: test {subject}, training {len(training)} persone, '
              f'{len(y)} finestre, soglia {threshold:.2f} WPM, device {device}', flush=True)
        for epoch in range(epochs):
            model.train()
            loss_sum = 0.
            for inputs, targets in loader:
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(inputs.to(device))
                loss = criterion(logits, targets.to(device))
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(targets)
            history.append({'model': model_name, 'heldout': subject, 'epoch': epoch + 1,
                            'training_loss': loss_sum / len(y)})
        # Test is evaluated once after a fixed epoch count, never for early stopping/tuning.
        model.eval()
        test_x = torch.from_numpy(((signals[subject] - mean) / std).astype('float32'))
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(test_x), batch_size):
                logits, _ = model(test_x[start:start + batch_size].to(device))
                probabilities.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
        probability = float(np.mean(probabilities))
        rows.append({'model': model_name, 'Subject': subject, 'reading_wpm': speeds[fold],
                     'threshold_wpm': threshold, 'y_true': int(speeds[fold] >= threshold),
                     'pred_prob': probability, 'pred_label': int(probability >= .5),
                     'baseline_label': int(labels.mean() >= .5),
                     'n_test_windows': len(test_x), 'train_subjects': ';'.join(training)})
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                        'model_name': model_name, 'channels': channels, 'samples': samples,
                        'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std),
                        'threshold_wpm': threshold, 'training_subjects': training,
                        'epochs': epochs, 'seed': seed + fold,
                        'model_options': dict(model_options or {}),
                        'graph_context': graph_context}, out / f'{model_name}_heldout_{subject}.pt')
            pd.DataFrame(rows).to_csv(out / f'{model_name}_predictions_PARTIAL.csv', index=False)
        del loader, model, optimizer, x, y, test_x
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return pd.DataFrame(rows), pd.DataFrame(history)


def classification_metrics(predictions):
    probability = predictions.pred_prob.to_numpy(float)
    entropy = -(xlogy(probability, probability) + xlogy(1 - probability, 1 - probability))
    return {'accuracy': float(accuracy_score(predictions.y_true, predictions.pred_label)),
            'f1_weighted': float(f1_score(predictions.y_true, predictions.pred_label, average='weighted', zero_division=0)),
            'cohen_kappa': float(cohen_kappa_score(predictions.y_true, predictions.pred_label)),
            'entropy_mean_nats': float(entropy.mean()),
            'entropy_std_subjects_nats': float(entropy.std(ddof=1)),
            'balanced_accuracy': float(balanced_accuracy_score(predictions.y_true, predictions.pred_label)),
            'auc': float(roc_auc_score(predictions.y_true, predictions.pred_prob)),
            'f1_fast': float(f1_score(predictions.y_true, predictions.pred_label, zero_division=0)),
            'correct_subjects': int((predictions.y_true == predictions.pred_label).sum()),
            'n_subjects': len(predictions),
            'baseline_balanced_accuracy': float(balanced_accuracy_score(predictions.y_true, predictions.baseline_label)),
            'confusion_matrix': confusion_matrix(predictions.y_true, predictions.pred_label, labels=[0, 1]).tolist()}
