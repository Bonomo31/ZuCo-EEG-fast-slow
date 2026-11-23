import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gradient_reversal import GradientReversal


class EEGNet(nn.Module):
    def __init__(self, num_classes=2, num_subjects=12, channels=128, samples=250, dropout_rate=0.8, use_adversarial=False):
        super().__init__()
        self.use_adversarial = use_adversarial
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(8)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout_rate)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 16, (1, 16), padding=(0, 8), groups=16, bias=False),
            nn.Conv2d(16, 16, (1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate)
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels, samples)
            self.feature_size = self.conv3(self.conv2(self.conv1(dummy))).numel()
        
        if self.use_adversarial:
            self.gradient_reversal = GradientReversal(alpha=1.0)
            self.subject_classifier = nn.Linear(self.feature_size, num_subjects)
        
        
        self.classifier = nn.Linear(self.feature_size, num_classes)

    def forward(self, x, *args, **kwargs):
        if x.dim() == 3: x = x.unsqueeze(1) # Aggiunge dimensione canale (1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        feats = x.view(x.size(0), -1)
        if self.use_adversarial:
            subject_feats = self.gradient_reversal(feats)
            subject_class = self.subject_classifier(subject_feats)
            return self.classifier(feats), subject_class
        else:
            return self.classifier(feats), None

# --- MODEL 2: EEGGCN ---
class GraphConvLayer(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.w = nn.Parameter(torch.Tensor(in_f, out_f))
        nn.init.xavier_uniform_(self.w)
    def forward(self, x, adj):
        # x: (B, 128, in_f), adj: (128, 128)
        return adj @ (x @ self.w)

class EEGGCN(nn.Module):
    def __init__(self, num_classes=2, channels=128, time_samples=500, use_adversarial=False, num_subjects=12, dropout_rate=0.5):
        super().__init__()
        self.use_adversarial = use_adversarial
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc_time = nn.Linear(time_samples, 64)
        self.gcn1 = GraphConvLayer(64, 32)
        self.gcn2 = GraphConvLayer(32, 16)
        self.classifier = nn.Linear(channels * 16, num_classes)
        if self.use_adversarial:
            self.gradient_reversal = GradientReversal(alpha=1.0)
            self.adversarial = nn.Sequential(
                self.gradient_reversal,
                nn.GELU(),
                nn.Linear(channels * 16, num_subjects)
            )

    def forward(self, x, adj, *args, **kwargs):
        # x: (B, 128, Time)
        
        x = torch.tanh(self.fc_time(x))
        x = self.dropout(x)
        
        x = torch.tanh(self.gcn1(x, adj))
        x = self.dropout(x)
        
        feats = torch.tanh(self.gcn2(x, adj))
        feats_flat = self.dropout(feats.view(x.size(0), -1))
        
        task_logits = self.classifier(feats_flat)
        if self.use_adversarial:
            subject_class = self.adversarial(feats_flat)
            return task_logits, subject_class
        return task_logits, None

# --- MODEL 3: EEG-Conformer ---
class EEGConformer(nn.Module):
    def __init__(self, num_classes=2, channels=128, time_samples=250, use_adversarial=False, num_subjects=12):
        super().__init__()
        self.use_adversarial = use_adversarial
        self.spatial = nn.Conv2d(1, 40, (channels, 1))
        self.temporal = nn.Conv2d(40, 40, (1, 25), padding=(0, 12))
        self.pool = nn.AvgPool2d((1, 5))
        
        dim = 40
        el = nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(el, num_layers=3)
        self.classifier = nn.Linear(dim * (time_samples // 5), num_classes)
        if self.use_adversarial:
            self.adversarial = nn.Sequential(
                nn.GELU(),
                GradientReversal(alpha=1.0),
                nn.Linear(dim * (time_samples // 5), num_subjects)
            )

    def forward(self, x, *args, **kwargs):
        if x.dim() == 3: x = x.unsqueeze(1)
        x = self.spatial(x)
        x = self.temporal(x)
        x = self.pool(x).squeeze(2).transpose(1, 2)
        x = self.transformer(x)
        task_logits = self.classifier(x.reshape(x.size(0), -1))
        if self.use_adversarial:
            subject_class = self.adversarial(x.reshape(x.size(0), -1))
            return task_logits, subject_class
        return task_logits, None
