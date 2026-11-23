import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gradient_reversal import GradientReversal


class AdaptiveGraphConv(nn.Module):
    """
    Adaptive Graph Convolutional Layer.
    
    Learns a functional adjacency matrix A_learnable that is added to the 
    standard physical/distance-based adjacency matrix A_fixed.
    
    H' = (A_fixed + A_adaptive) * H * W
    """
    def __init__(self, in_features, out_features, num_nodes):
        super(AdaptiveGraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_nodes = num_nodes
        self.bn = nn.BatchNorm1d(out_features)
        
        # Standard GCN weights
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        
        # Learnable Adjacency Parameter
        # We initialize it to small random values or zeros
        self.adj_learn = nn.Parameter(torch.FloatTensor(num_nodes, num_nodes))
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.xavier_uniform_(self.adj_learn)

    def forward(self, x, adj_fixed):
        """
        Args:
            x: (Batch, Nodes, In_Features)
            adj_fixed: (Batch, Nodes, Nodes) or (Nodes, Nodes) - The static graph
        Returns:
            out: (Batch, Nodes, Output_Features)
        """
        # Ensure adj_fixed is on the same device
        if adj_fixed.device != self.adj_learn.device:
            adj_fixed = adj_fixed.to(self.adj_learn.device)
            
        adj_final = adj_fixed + self.adj_learn
        
        # Optional: Row-normalize the final adjacency to prevent signal explosion
        # D_inv = ...
        # For now, we rely on the network to learn weights that scale appropriately.
        
        # 2. Standard GCN operation
        # Support = x * W
        support = torch.matmul(x, self.weight)
        
        # Out = A_final * Support
        if adj_final.dim() == 2:
            output = torch.matmul(adj_final, support)
        else:
            # If adj_fixed was batched, adj_learn broadcasts? 
            # Ideally adj_learn is (N, N), added to (B, N, N) -> (B, N, N)
            output = torch.matmul(adj_final, support)
        output = output.transpose(1, 2) 
        output = self.bn(output) # Add self.bn = nn.BatchNorm1d(out_features) in __init__
        output = output.transpose(1, 2)        
        return output + self.bias

class EEG_GCN_v3(nn.Module):
    """
    EEG Graph Convolutional Network v3 (The "Novel" Architecture).
    
    Key Innovations:
    1. Adaptive Graph Learning: Learns to refine the graph structure during training.
    2. Transformer Temporal Aggregation: Uses Self-Attention to aggregate time tokens.
    """
    def __init__(self, num_nodes, input_time_length, num_classes=13, hidden_dim=64, num_gcn_layers=2, num_transformer_layers=2, nhead=4, use_adversarial=True, num_subjects=12, **kwargs):
        super(EEG_GCN_v3, self).__init__()
        
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_gcn_layers = num_gcn_layers
        self.use_adversarial = use_adversarial
        self.input_norm = nn.LayerNorm(input_time_length)
        # --- 1. Feature Extractor ---
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_time_length, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.7)
        )
        
        # --- 2. Adaptive Graph Convolutions ---
        self.gcn_layers = nn.ModuleList([AdaptiveGraphConv(hidden_dim, hidden_dim, num_nodes) for _ in range(num_gcn_layers)])
        self.bn_gcn = nn.BatchNorm1d(num_nodes) # Batch norm over nodes? Shape issues usually. 
        # Let's stick to LayerNorm or simple dropout.
        self.gcn_lns = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_gcn_layers)])
        
        self.flat_dim = num_nodes * hidden_dim
        self.transformer_input_dim = 128
        self.node_proj = nn.Linear(self.flat_dim, self.transformer_input_dim)
        
        self.pos_encoder = nn.Parameter(torch.zeros(1, 500, self.transformer_input_dim))
        

        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.transformer_input_dim, 
            nhead=nhead, 
            dim_feedforward=self.transformer_input_dim,
            dropout=0.3,
            activation='gelu',
            batch_first=True # (Batch, Seq, Feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        
        # Attention Pooling (to get a single vector from sequence)
        # We use a simple attention mechanism to pool the transformer outputs
        self.pooling_attention = nn.Sequential(
            nn.Linear(self.transformer_input_dim, 1),
            nn.Tanh()
        )
        self.feature_layer = nn.Linear(self.transformer_input_dim, 8)
        self.bn_bridge = nn.BatchNorm1d(self.transformer_input_dim)
        self.instance_norm = nn.InstanceNorm1d(input_time_length)
        self.feature_layer_sub = nn.Linear(self.transformer_input_dim, 8)
        # --- 4. Classifier ---
        self.classifier = nn.Sequential(
            nn.LayerNorm(8),
            nn.GELU(),
            # nn.Dropout(0.3),
            nn.Linear(8, num_classes)
        )
        self.gradient_reversal = GradientReversal(alpha=1)
        if self.use_adversarial:
            self.adversarial = nn.Sequential(
                self.gradient_reversal,
                nn.LayerNorm(8),
                nn.GELU(),
                # nn.Dropout(0.3),
                nn.Linear(8, num_subjects),
            )

    def forward(self, x, adj, labels=None, lengths=None):
        """
        x: (Batch, Tokens, Nodes, Features)
        adj: (Batch, Nodes, Nodes) or (Nodes, Nodes)
        lengths: (Batch,)
        """
        if x.ndim == 3:
            x = x.unsqueeze(3)
        B, T, N, _F = x.shape
        
        # --- Step 1: Fold Batch and Time for Node-wise Ops ---
        x_reshaped = x.view(B * T, N, _F)
        
        # InstanceNorm1d expects (Batch, Channels, Length). 
        # We want to normalize features, so we transpose to (B*T, Features, Nodes)
        x_reshaped = x_reshaped.transpose(1, 2)
        x_reshaped = self.instance_norm(x_reshaped)
        x_reshaped = x_reshaped.transpose(1, 2)
        
        x_reshaped = torch.tanh(x_reshaped)
        if self.training:
            # Removed the 70% noise injection as it destroys PSD features
            # Added a light spatial dropout or noise instead if needed, but for now just pass
            noise = torch.randn_like(x_reshaped)
            x_reshaped = x_reshaped + 0.05 * noise
        # Feature Extraction
        
        out = self.feature_extractor(x_reshaped) # (B*T, N, H)
        
        # --- Step 2: Adaptive GCN ---
        # Helper to expand adj if necessary
        # We use the same 'adj' for all time steps. 
        # If adj is (B, N, N), we need to repeat it for T? 
        # Typically adj is static (N, N) or (B, N, N). 
        # If (B, N, N), we need to repeat_interleave to match B*T.
        
        if adj.dim() == 3 and adj.shape[0] == B:
            # Expand to (B*T, N, N)
            adj_expanded = adj.repeat_interleave(T, dim=0)
        else:
            adj_expanded = adj
            
        # GCN Layers
        residual = out
        for i in range(self.num_gcn_layers):
            out = self.gcn_layers[i](out, adj_expanded)
            out = self.gcn_lns[i](out)
            out = F.gelu(out)
            if i < self.num_gcn_layers - 1:
                out = F.dropout(out, 0.3, training=self.training)
        
        out = out + residual # Residual connection
        
        # --- Step 3: Unfold and Flatten Nodes for Transformer ---
        # (B*T, N, H) -> (B, T, N, H)
        out = out.view(B, T, N, self.hidden_dim)
        
        # Flatten Nodes: (B, T, N*H)
        # We treat the entire brain state at time t as a single token embedding
        transformer_input = out.view(B, T, -1)
        transformer_input = self.node_proj(transformer_input)
        B, T, D = transformer_input.shape
        transformer_input = transformer_input.view(B * T, D)
        transformer_input = self.bn_bridge(transformer_input)
        transformer_input = transformer_input.view(B, T, D) 
        
        # --- Step 4: Transformer ---
        # Add Positional Encoding
        # We slice pos_encoder to match T
        if T > self.pos_encoder.shape[1]:
            # Simple handling for over-length: truncate input or interpolate pos (we truncate for safety/speed)
            # transformer_input = transformer_input[:, :self.pos_encoder.shape[1], :]
             pass # Let's assume T fits for now or pos_encoder broadcasts
        
        # Safe slicing
        seq_len = min(T, self.pos_encoder.shape[1])
        transformer_input = transformer_input[:, :seq_len, :] + self.pos_encoder[:, :seq_len, :]
        
        # Create Padding Mask for Transformer
        # Mask is (B, T), True where value is Padding.
        src_key_padding_mask = None
        if lengths is not None:
            # (B, T) boolean mask
            src_key_padding_mask = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T) >= lengths.unsqueeze(1)
            # Ensure mask matches truncated seq_len if T > 500
            src_key_padding_mask = src_key_padding_mask[:, :seq_len]
            # Transformer expects True for PADDING
        
        # Apply Transformer
        # (B, T, N*H)
        transformer_out = self.transformer_encoder(transformer_input, src_key_padding_mask=src_key_padding_mask)
        
        # --- Step 5: Pooling ---
        # We want to aggregate the T time steps.
        # Simple option: Take the [CLS] token (if we had one) or Mean Pooling.
        # We'll use Attention Pooling (Weighted Sum).
        
        # Scores: (B, T, 1)
        attn_scores = self.pooling_attention(transformer_out)
        
        if src_key_padding_mask is not None:
            # Mask padding positions with -inf
            attn_scores = attn_scores.masked_fill(src_key_padding_mask.unsqueeze(-1), float('-inf'))
            
        attn_weights = F.softmax(attn_scores, dim=1) # (B, T, 1)
        
        # Weighted Sum: sum((B, T, 1) * (B, T, Emb)) -> (B, Emb)
        context_vector = torch.sum(transformer_out * attn_weights, dim=1)
        
        # --- Step 6: Classifier ---
        context_vector_task = self.feature_layer(context_vector)
        constext_vector_subject = self.feature_layer_sub(context_vector)

        logits = self.classifier(context_vector_task)
        
        if self.use_adversarial:
            if labels is None:
                return logits, None
            
            adversarial_input = constext_vector_subject
            subject = self.adversarial(adversarial_input)
            return logits, subject, context_vector_task, constext_vector_subject
        return logits, logits, context_vector
