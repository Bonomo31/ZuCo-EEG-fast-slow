import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gnn_v3 import AdaptiveGraphConv
from models.gradient_reversal import GradientReversal
from models.kan import KAN, KANLinear


class KANGraphConv(nn.Module):
    """
    Graph Convolutional Layer fused with KAN.
    
    Standard GCN:  Z = A * X * W
    KAN-GCN:       Z = A * KAN(X)
    
    We replace the linear transformation W with a KANLinear layer.
    The learnable adjacency matrix is added to the fixed adjacency.
    """
    def __init__(self, in_features, out_features, bias=True, num_nodes=128):
        super(KANGraphConv, self).__init__()
        # Replace Linear W with KANLinear
        self.kan_transform = KANLinear(in_features, out_features, grid_size=5, spline_order=3)
        self.bias = nn.Parameter(torch.FloatTensor(out_features)) if bias else None
        self.adj_learnable = nn.Parameter(torch.FloatTensor(num_nodes, num_nodes)) # Learnable adjacency matrix
        self.reset_parameters()
        
    def reset_parameters(self):
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        # Initialize adjacency with small values to avoid exploding gradients early
        nn.init.xavier_uniform_(self.adj_learnable, gain=0.1) 
            
    def forward(self, x, adj):
        """
        x: (Batch, Nodes, In_Features)
        adj: (Batch, Nodes, Nodes) or (Nodes, Nodes)
        """
        
        # 1. Non-linear Transformation (KAN) before aggregation
        # H_trans = KAN(X)
        support = self.kan_transform(x) # (Batch, Nodes, Out_Features)
        
        # 2. Aggregation
        # Out = (A + A_learnable) * H_trans
        # We add Tanh to bound the learnable part for stability
        adj_learnt = adj + torch.tanh(self.adj_learnable) 
        
        if adj.dim() == 2:
            output = torch.matmul(adj_learnt, support)
        else:
            output = torch.matmul(adj_learnt, support)
            
        if self.bias is not None:
            output = output + self.bias
            
        return output

class EEG_GCN_v4(nn.Module):
    """
    EEG KAN-GCN v4.
    
    Fusion of:
    1. KAN Feature Extractor (Replacing MLP)
    2. KAN-Graph Convolution with Learnable Adjacency (Replacing Standard GCN)
    3. Transformer Temporal Aggregation (Retained from v3 as it is state of the art)
    """
    def __init__(self, num_nodes, input_time_length, num_classes=13, hidden_dim=64, num_transformer_layers=2, nhead=4, use_adversarial=True, num_subjects=12):
        super(EEG_GCN_v4, self).__init__()
        
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.use_adversarial = use_adversarial
        
        # --- 0. Input Normalization ---
        # Critical for KAN: Inputs must be roughly in [-1, 1] range for grid to work
        self.input_norm = nn.LayerNorm(input_time_length)
        
        # --- 1. KAN Feature Extractor ---
        # Replacing standard linear+relu with KAN
        # Input: input_time_length -> Hidden
        self.feature_extractor = KAN([input_time_length, hidden_dim * 2, hidden_dim]) 
        # Making it slightly deeper to leverage KAN's power
        
        # --- 2. KAN-Graph Convolutions ---
        self.gc1 = KANGraphConv(hidden_dim, hidden_dim, num_nodes=num_nodes)
        self.gc2 = KANGraphConv(hidden_dim, hidden_dim, num_nodes=num_nodes)
        
        self.ln_feat = nn.LayerNorm(hidden_dim) # To stabilize KAN output
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # --- 3. Transformer Temporal Aggregation ---
        # (Same as v3, works well)
        self.transformer_input_dim = num_nodes * hidden_dim
        self.pos_encoder = nn.Parameter(torch.zeros(1, 500, self.transformer_input_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.transformer_input_dim, 
            nhead=nhead, 
            dim_feedforward=self.transformer_input_dim * 2,
            dropout=0.3,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        
        self.pooling_attention = nn.Sequential(
            nn.Linear(self.transformer_input_dim, 1),
            nn.Tanh()
        )

        
        # --- 4. Classifier ---
        # Use a simple KAN for classification too? Or simple linear?
        # Let's use KAN for consistency!
        self.classifier = KAN([self.transformer_input_dim, 64, num_classes])

        if self.use_adversarial:
            self.adversarial = nn.Sequential(
                nn.GELU(),
                nn.Dropout(0.3),
                GradientReversal(alpha=0.5),
                KAN([64, num_subjects], grid_size=5, spline_order=3),
            )

    def forward(self, x, adj, lengths=None):
        B, T, N, FeatDim = x.shape
        x_reshaped = x.view(B * T, N, FeatDim)
        
        # 1. KAN Feature Extraction
        # a. Normalize Input
        # x is (B, T, N, F)
        x = self.input_norm(x)
        
        # KAN expects (Batch, Feats), so we flatten and unflatten or use forward properly
        # Our KAN handles (Batch, In)
        # Reshape to (B*T*N, F) for KAN op
        x_flat = x.view(-1, FeatDim)
        out_flat = self.feature_extractor(x_flat)
        out = out_flat.view(B*T, N, -1) # (B*T, N, H)
        
        # 2. KAN-GCN
        if adj.dim() == 3 and adj.shape[0] == B:
            adj_expanded = adj.repeat_interleave(T, dim=0)
        else:
            adj_expanded = adj
        
        # Normalize feature extractor output before GCN layers to prevent explosion
        out = self.ln_feat(out)
        
        # Layer 1
        residual = out
        out = self.gc1(out, adj_expanded)
        out = self.ln1(out)
        out = F.gelu(out) # KAN has its own activation but extra nonlinearity doesn't hurt
        
        # Layer 2
        out = self.gc2(out, adj_expanded)
        out = self.ln2(out)
        out = F.gelu(out)
        out = out + residual
        
        # 3. Transformer
        out = out.view(B, T, N, self.hidden_dim)
        transformer_input = out.view(B, T, -1) 
        
        seq_len = min(T, self.pos_encoder.shape[1])
        transformer_input = transformer_input[:, :seq_len, :] + self.pos_encoder[:, :seq_len, :]
        
        src_key_padding_mask = None
        if lengths is not None:
            src_key_padding_mask = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T) >= lengths.unsqueeze(1)
        
        transformer_out = self.transformer_encoder(transformer_input, src_key_padding_mask=src_key_padding_mask)
        
        # 4. Pooling
        attn_scores = self.pooling_attention(transformer_out)
        if src_key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(src_key_padding_mask.unsqueeze(-1), float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        context_vector = torch.sum(transformer_out * attn_weights, dim=1)
        
        # 5. KAN Classification
        logits = self.classifier(context_vector)
        if self.use_adversarial:
            subject = self.adversarial(context_vector)
            return logits, subject
        return logits, logits
