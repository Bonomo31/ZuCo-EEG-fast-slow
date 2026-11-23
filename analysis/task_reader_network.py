"""Nested reader classification, copied from the frozen physical-window runner.
Only architecture/options/graph configuration is generalized. The original
physical_window_readers.py remains unchanged for provenance of earlier runs.
"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd
from analysis.physical_window_readers import _recover

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def model_source_hashes(project):
    paths=list((project/'models').rglob('*.py'))+list((project/'tcformer').rglob('*.py'))
    return {str(p.relative_to(project)):sha256(p) for p in sorted(paths)}

def graph_digest(graph):
    if graph is None:return None
    h=hashlib.sha256()
    for key,value in sorted(graph.items()):
        h.update(key.encode())
        if hasattr(value,'detach'): h.update(value.detach().cpu().numpy().tobytes())
        else:h.update(json.dumps(value,sort_keys=True).encode())
    return h.hexdigest()

def run_reader_network(signals, reader_profiles, output, source_name, seed=42, max_epochs=100, patience=15, model_name="EEGNet", model_options=None, graph_context=None):
    """Same existing EEGNet, nested reader-level validation, average fixed windows.

    Fixed count of windows per common text makes this an equal-text/reader
    average, not weighting longer readings by their number of samples.
    """
    import shutil
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import StratifiedKFold
    from run_waveform_readers import fit_channel_scaler, build_existing_model, NonSingletonBatches, classification_metrics
    OUTPUT=Path(output); OUTPUT.mkdir(parents=True,exist_ok=True)
    MODEL_NAMES=[model_name];MODEL_OPTIONS={model_name: dict(model_options or {})}
    SEED=seed;MAX_EPOCHS=max_epochs;PATIENCE=patience;MIN_DELTA=.0001
    INNER_FOLDS=3;BATCH_SIZE=16;LEARNING_RATES=[.001,.0003]
    DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reader_profiles=reader_profiles.sort_values('Subject').reset_index(drop=True)
    if set(signals)!=set(reader_profiles.Subject) or len({v.shape for v in signals.values()})!=1:
        raise ValueError('Servono le stesse finestre per tutte le persone.')
    parent_cfg=OUTPUT.parent/'data_config.json'
    if not parent_cfg.is_file():raise FileNotFoundError('Manca data_config.json del nuovo esperimento.')
    from run_waveform_readers import __file__ as runner_file
    model_file=Path(runner_file).parent/'models/model_single_fixation.py'
    cfg=dict(source=source_name,model=model_name,model_options=MODEL_OPTIONS[model_name],
             graph_sha256=graph_digest(graph_context),runner_sha256=sha256(Path(__file__)),
             registry_sha256=sha256(Path(__file__).parents[1]/'models/benchmark_registry.py'),
             helper_sha256={p:sha256(Path(__file__).parents[1]/p) for p in ['run_waveform_readers.py','analysis/physical_window_readers.py']},
             model_sources=model_source_hashes(Path(__file__).parents[1]),
             seed=SEED,max_epochs=MAX_EPOCHS,patience=PATIENCE,
             inner_folds=3,batch=16,learning_rates=LEARNING_RATES,target='reader',
             model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
             data_sha256=hashlib.sha256(parent_cfg.read_bytes()).hexdigest())
    cfg_path=OUTPUT/'config.json'
    if cfg_path.is_file() and json.loads(cfg_path.read_text())!=cfg:
        raise ValueError('Configurazione NN diversa: nuova OUTPUT necessaria.')
    cfg_path.write_text(json.dumps(cfg,indent=2))
    def make_training(name, train_ids, learning_rate, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        reference = reader_profiles.set_index('Subject').reading_wpm
        cutoff = float(reference.loc[train_ids].median())
        labels = (reference.loc[train_ids].to_numpy() >= cutoff).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError('Training con una sola classe.')
        mean, std = fit_channel_scaler(signals, train_ids)
        x = np.concatenate([(signals[s] - mean) / std for s in train_ids]).astype('float32')
        y = np.concatenate([np.full(len(signals[s]), label, dtype=np.int64) for s, label in zip(train_ids, labels)])
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_sampler=NonSingletonBatches(len(y), BATCH_SIZE, torch.Generator().manual_seed(seed)))
        channels, samples = x.shape[1:]
        model = build_existing_model(name, channels, samples, MODEL_OPTIONS.get(name, {}), graph_context).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        counts = np.bincount(y, minlength=2)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=DEVICE))
        return (model, optimizer, criterion, loader, mean, std, cutoff)

    def train_one_epoch(model, optimizer, criterion, loader):
        model.train()
        total_loss, count = (0.0, 0)
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x.to(DEVICE))
            loss = criterion(logits, y.to(DEVICE))
            if not torch.isfinite(loss):
                raise ValueError('Loss non finita.')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            count += len(y)
        return total_loss / count

    def predict_people(model, mean, std, ids):
        model.eval()
        scores = []
        with torch.no_grad():
            for subject in ids:
                x = torch.from_numpy(((signals[subject] - mean) / std).astype('float32'))
                probabilities = []
                for start in range(0, len(x), BATCH_SIZE):
                    logits, _ = model(x[start:start + BATCH_SIZE].to(DEVICE))
                    probabilities.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
                scores.append(float(np.mean(probabilities)))
        scores = np.asarray(scores)
        if not np.isfinite(scores).all():
            raise ValueError('Punteggi non finiti.')
        return scores

    def choose_epochs(name, train_ids, validation_ids, learning_rate, seed):
        assert set(train_ids).isdisjoint(validation_ids)
        model, optimizer, criterion, loader, mean, std, cutoff = make_training(name, train_ids, learning_rate, seed)
        truth = (reader_profiles.set_index('Subject').loc[validation_ids, 'reading_wpm'].to_numpy() >= cutoff).astype(int)
        best_loss, best_epoch, wait, curve = (np.inf, 0, 0, [])
        for epoch in range(1, MAX_EPOCHS + 1):
            training_loss = train_one_epoch(model, optimizer, criterion, loader)
            scores = np.clip(predict_people(model, mean, std, validation_ids), 1e-07, 1 - 1e-07)
            validation_loss = float(-(truth * np.log(scores) + (1 - truth) * np.log1p(-scores)).mean())
            curve.append({'epoch': epoch, 'training_loss': training_loss, 'validation_subject_loss': validation_loss})
            if validation_loss < best_loss - MIN_DELTA:
                best_loss, best_epoch, wait = (validation_loss, epoch, 0)
            else:
                wait += 1
            if epoch % 10 == 0:
                print(f'    epoca {epoch}: train={training_loss:.4f}, validation={validation_loss:.4f}', flush=True)
            if wait >= PATIENCE:
                break
        del model, optimizer, loader
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        return (best_epoch, best_loss, curve)

    namespace=dict(globals());namespace.update(locals())
    files=['predictions_PROGRESS.csv','inner_selection.csv','inner_curves.csv','refit_curves.csv']
    if all((OUTPUT/f).is_file() for f in files):
        RESUME_DONE,RESUME_ROWS=_recover(OUTPUT,OUTPUT,namespace)
    else:
        RESUME_DONE=set();RESUME_ROWS={k:[] for k in ['prediction_rows','selection_rows','curve_rows','refit_rows']}
    # CELLA 5 — LOSO esterna + scelta interna di learning rate ed epoche
    names = reader_profiles.Subject.to_numpy()
    speed_by_subject = reader_profiles.set_index('Subject').reading_wpm
    prediction_rows, selection_rows, curve_rows, refit_rows = (RESUME_ROWS[k] for k in ['prediction_rows','selection_rows','curve_rows','refit_rows'])
    (OUTPUT / 'status.json').write_text(json.dumps({'state': 'running'}))
    try:
        for name in MODEL_NAMES:
            for outer_index, test_subject in enumerate(names):
                if (name, str(test_subject)) in RESUME_DONE:
                    print(f'GIA SALVATO: {name} / {test_subject}', flush=True)
                    continue
                outer_ids = names[names != test_subject]
                split_labels = (speed_by_subject.loc[outer_ids] >= speed_by_subject.loc[outer_ids].median()).astype(int)
                if split_labels.value_counts().min() < INNER_FOLDS:
                    raise ValueError('Troppi pochi soggetti per tre split interni stratificati.')
                splitter = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
                splits = list(splitter.split(outer_ids, split_labels))
                candidates = []
                print(f'\n{name}: TEST ESTERNO {test_subject}', flush=True)
                for lr in LEARNING_RATES:
                    fold_losses, fold_sizes, fold_epochs = [], [], []
                    for inner_index, (train_index, val_index) in enumerate(splits):
                        train_ids, val_ids = outer_ids[train_index].tolist(), outer_ids[val_index].tolist()
                        assert test_subject not in train_ids + val_ids
                        print(f'  lr={lr}, split interno {inner_index + 1}', flush=True)
                        epoch, val_loss, curve = choose_epochs(name, train_ids, val_ids, lr,
                            SEED + 100 * outer_index + inner_index)
                        fold_losses.append(val_loss); fold_sizes.append(len(val_ids)); fold_epochs.append(epoch)
                        selection_rows.append({'model': name, 'heldout': test_subject, 'lr': lr,
                            'inner_fold': inner_index, 'best_epoch': epoch, 'best_validation_loss': val_loss,
                            'training_subjects': ';'.join(train_ids), 'validation_subjects': ';'.join(val_ids)})
                        curve_rows.extend({'model': name, 'heldout': test_subject, 'lr': lr,
                            'inner_fold': inner_index, **row} for row in curve)
                    candidates.append({'lr': lr, 'validation_loss': float(np.average(fold_losses, weights=fold_sizes)),
                                       'epochs': int(np.median(fold_epochs))})
                selected = min(candidates, key=lambda row: row['validation_loss'])
                print(f'  Refit su tutti i {len(outer_ids)} soggetti training con:', selected, flush=True)
                model, optimizer, criterion, loader, mean, std, cutoff = make_training(
                    name, outer_ids.tolist(), selected['lr'], SEED + 100 * outer_index + 99)
                for epoch in range(1, selected['epochs'] + 1):
                    loss = train_one_epoch(model, optimizer, criterion, loader)
                    refit_rows.append({'model': name, 'heldout': test_subject, 'epoch': epoch, 'training_loss': loss})
                # Prima e unica valutazione del test esterno, dopo tutte le scelte.
                score = float(predict_people(model, mean, std, [test_subject])[0])
                prediction_rows.append({'model': name, 'Subject': test_subject,
                    'reading_wpm': float(speed_by_subject.loc[test_subject]), 'threshold_wpm': cutoff,
                    'y_true': int(speed_by_subject.loc[test_subject] >= cutoff),
                    'pred_prob': score, 'pred_label': int(score >= .5),
                    'baseline_label': int((speed_by_subject.loc[outer_ids] >= cutoff).mean() >= .5),
                    'learning_rate_selected': selected['lr'], 'epochs_selected': selected['epochs'],
                    'train_subjects': ';'.join(outer_ids)})
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'model_name': name, 'model_options': MODEL_OPTIONS.get(name, {}),
                    'channels': mean.shape[1], 'samples': signals[test_subject].shape[-1],
                    'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std), 'graph_context': graph_context,
                    'threshold_wpm': cutoff, 'training_subjects': outer_ids.tolist(), 'selected': selected},
                    OUTPUT / f'{name}_heldout_{test_subject}.pt')
                pd.DataFrame(prediction_rows).to_csv(OUTPUT / 'predictions_PROGRESS.csv', index=False)
                pd.DataFrame(selection_rows).to_csv(OUTPUT / 'inner_selection.csv', index=False)
                pd.DataFrame(curve_rows).to_csv(OUTPUT / 'inner_curves.csv', index=False)
                pd.DataFrame(refit_rows).to_csv(OUTPUT / 'refit_curves.csv', index=False)
                del model, optimizer, loader
                gc.collect()
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
        (OUTPUT / 'status.json').write_text(json.dumps({'state': 'complete'}))
    except BaseException:
        pd.DataFrame(curve_rows).to_csv(OUTPUT / 'inner_curves_PROGRESS.csv', index=False)
        (OUTPUT / 'status.json').write_text(json.dumps({'state': 'incomplete'}))
        raise


    predictions=pd.DataFrame(prediction_rows)
    assert len(predictions)==len(reader_profiles) and predictions.Subject.is_unique
    summary=classification_metrics(predictions)
    summary['confusion_matrix']=json.dumps(summary['confusion_matrix'])
    result=pd.DataFrame([dict(model=model_name,source=source_name,**summary)])
    predictions.to_csv(OUTPUT/'predictions_COMPLETE.csv',index=False)
    result.to_csv(OUTPUT/'metrics_COMPLETE.csv',index=False)
    return result
