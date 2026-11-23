"""Adapters for every classifier architecture in the active repository.

No auxiliary layers (KANLinear, attention blocks, etc.) are standalone classifiers.
Graph inputs must come from verified electrode metadata, not a truncated montage.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

MODEL_NAMES = ['EEGNet', 'EEGConformer', 'EEGGCN', 'EEG_GCN', 'EEG_GCN_v2',
               'EEG_GCN_v3', 'EEG_GCN_v4', 'BrainFormer', 'TCFormer']
DEFAULT_OPTIONS = {'EEG_GCN_v2': {'hidden_dim': 8}, 'EEG_GCN_v4': {'hidden_dim': 8}}
GRAPH_MODELS = {'EEGGCN', 'EEG_GCN', 'EEG_GCN_v2', 'EEG_GCN_v3', 'EEG_GCN_v4', 'BrainFormer'}


def graph_context_from_csv(path, channels=105, verified=False):
    if not verified:
        raise ValueError('La mappa deve essere verificata per ordine, unità e corrispondenza EEG.')
    table = pd.read_csv(path).sort_values('channel_index').reset_index(drop=True)
    if not {'channel_index', 'label', 'x', 'y', 'z'}.issubset(table.columns):
        raise ValueError('CSV richiesto: channel_index,label,x,y,z, con region facoltativa per BrainFormer.')
    if not np.array_equal(table.channel_index, np.arange(channels)):
        raise ValueError('Indici canale non corrispondenti al tensore EEG.')
    if table.label.isna().any() or not table.label.is_unique:
        raise ValueError('Etichette canale mancanti/duplicate.')
    xyz = table[['x', 'y', 'z']].to_numpy(float)
    radii = np.linalg.norm(xyz, axis=1)
    if not np.isfinite(xyz).all() or not ((radii > .02) & (radii < .25)).all():
        raise ValueError('Verificare coordinate in metri nel sistema head.')
    if len(np.unique(xyz, axis=0)) != channels:
        raise ValueError('Coordinate duplicate.')

    def normalized_graph(coordinates):
        distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
        weights = np.exp(-distances ** 2 / (2 * .1 ** 2))
        weights[weights < .5] = 0
        scale = 1 / np.sqrt(weights.sum(axis=1))
        return torch.tensor(weights * scale[:, None] * scale[None, :], dtype=torch.float32)

    result = {'adjacency': normalized_graph(xyz), 'channel_labels': table.label.tolist()}
    if 'region' in table and table.region.notna().all():
        if not table.region.astype(str).str.strip().ne('').all():
            raise ValueError('Regioni vuote.')
        regions = table.groupby('region', sort=True)[['x', 'y', 'z']].mean()
        if len(regions) < 2:
            raise ValueError('BrainFormer richiede almeno due gruppi definiti dai metadati.')
        result['area_adjacency'] = normalized_graph(regions.to_numpy())
        result['area_labels'] = regions.index.tolist()
    return result


class WaveformAdapter(nn.Module):
    def __init__(self, model, name, adjacency=None):
        super().__init__()
        self.model, self.name = model, name
        self.register_buffer('adjacency', adjacency)

    def forward(self, x):
        if self.name == 'EEGGCN':
            result = self.model(x, self.adjacency)
        elif self.name in {'EEG_GCN', 'EEG_GCN_v2', 'EEG_GCN_v3', 'EEG_GCN_v4'}:
            # A fixed sentence window is one token with 500 features per electrode.
            result = self.model(x.unsqueeze(1), self.adjacency,
                                lengths=torch.ones(len(x), device=x.device, dtype=torch.long))
        elif self.name == 'BrainFormer':
            result = self.model(x.unsqueeze(1))
        else:
            result = self.model(x)
        logits = result[0] if isinstance(result, tuple) else result
        if logits.shape != (len(x), 2):
            raise ValueError(f'{self.name}: output {tuple(logits.shape)}, atteso batch x 2.')
        return logits, None


def make_benchmark_model(name, channels, samples, options=None, graph_context=None):
    if name not in MODEL_NAMES:
        raise ValueError(f'Modello sconosciuto: {name}')
    options = dict(options or {})
    adjacency = None
    if name in GRAPH_MODELS:
        if graph_context is None or 'adjacency' not in graph_context:
            raise ValueError('Manca il grafo ottenuto dalle coordinate verificate dei canali.')
        adjacency = graph_context['adjacency']
        if adjacency.shape != (channels, channels) or not torch.isfinite(adjacency).all():
            raise ValueError('Grafo non corrispondente ai canali EEG.')
    if name in {'EEG_GCN_v2', 'EEG_GCN_v4'} and channels * options.get('hidden_dim', 64) > 2048:
        raise ValueError('Configurazione molto grande: dichiarare hidden_dim ridotto prima del confronto '
                         '(DEFAULT_OPTIONS usa 8), senza riduzioni automatiche nascoste.')
    if name == 'EEGNet':
        from models.model_single_fixation import EEGNet
        model = EEGNet(num_classes=2, channels=channels, samples=samples, use_adversarial=False, **options)
    elif name == 'EEGConformer':
        from models.model_single_fixation import EEGConformer
        model = EEGConformer(num_classes=2, channels=channels, time_samples=samples, use_adversarial=False, **options)
    elif name == 'EEGGCN':
        from models.model_single_fixation import EEGGCN
        model = EEGGCN(num_classes=2, channels=channels, time_samples=samples, use_adversarial=False, **options)
    elif name == 'EEG_GCN':
        from models.gnn import EEG_GCN
        model = EEG_GCN(channels, samples, num_classes=2, **options)
    elif name == 'EEG_GCN_v2':
        from models.gnn_v2 import EEG_GCN_v2
        model = EEG_GCN_v2(channels, samples, num_classes=2, use_adversarial=False, **options)
    elif name == 'EEG_GCN_v3':
        from models.gnn_v3 import EEG_GCN_v3
        model = EEG_GCN_v3(channels, samples, num_classes=2, use_adversarial=False, **options)
    elif name == 'EEG_GCN_v4':
        from models.gnn_v4 import EEG_GCN_v4
        model = EEG_GCN_v4(channels, samples, num_classes=2, use_adversarial=False, **options)
    elif name == 'BrainFormer':
        from models.brainformer import BrainFormer
        if 'area_adjacency' not in graph_context:
            raise ValueError('BrainFormer richiede anche region nel CSV per costruire il grafo delle aree.')
        areas = graph_context['area_adjacency']
        model = BrainFormer(C=channels, N=len(areas), Tw=samples, E=8,
                            A_fixed=adjacency, M_fixed=areas, **options)
    else:
        from models.tcformer import TCFormerModule
        model = TCFormerModule(n_channels=channels, n_classes=2, **options)
    return WaveformAdapter(model, name, adjacency)


def preflight_models(channels=105, samples=500, graph_context=None, options_by_model=None):
    """Forward/backward on artificial input only; never an EEG performance estimate."""
    rows = []
    for name in MODEL_NAMES:
        model = None
        try:
            model = make_benchmark_model(name, channels, samples,
                                         (options_by_model or {}).get(name, {}), graph_context)
            model.train()
            logits, _ = model(torch.randn(2, channels, samples))
            loss = nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
            if not torch.isfinite(loss):
                raise ValueError('Loss non finita.')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Gradienti non finiti.')
            rows.append({'model': name, 'status': 'ready',
                         'parameters': sum(p.numel() for p in model.parameters()), 'reason': ''})
        except Exception as exc:
            rows.append({'model': name, 'status': 'not_ready', 'parameters': None,
                         'reason': f'{type(exc).__name__}: {exc}'})
        finally:
            del model
    return pd.DataFrame(rows)
