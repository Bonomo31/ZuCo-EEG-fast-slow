import torch
import torch.nn as nn
import torch.nn.functional as F

from models.gnn import GraphConv
from models.gradient_reversal import GradientReversal


class ChannelAttention(nn.Module):
    """
    Channel-level Attention Mechanism.
    
    This layer computes a weight for each channel (node) in the graph and aggregates 
    the channel features into a single vector representation using a weighted sum.
    
    Args:
        in_features (int): Dimensionality of input features per channel.
        hidden_dim (int): Dimensionality of the internal attention scoring mechanism.
    """
    def __init__(self, in_features, hidden_dim=64):
        super(ChannelAttention, self).__init__()
        
        # We project the input to a hidden space to compute importance scores
        self.projection = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1) # scalar score per channel
        )

    def forward(self, x):
        if isinstance(x, tuple):
            x, _ = x
        """
        Forward pass for Channel Attention.

        Args:
            x (torch.Tensor): Input tensor of shape (Batch, Num_Nodes, In_Features).
                              Note: If the input comes from the time-folded batch (B*T),
                              the first dimension is effectively the batch size.

        Returns:
            out (torch.Tensor): Aggregated feature vector of shape (Batch, In_Features).
            attn_weights (torch.Tensor): Attention weights (Batch, Num_Nodes, 1).
        """
        # x: (Batch, N, Fin)
        
        # Compute attention scores: (Batch, N, 1)
        scores = self.projection(x)
        
        # Normalize scores across the nodes dimension (dim=1)
        attn_weights = F.softmax(scores, dim=1)
        
        # Weighted sum of inputs: sum( (Batch, N, 1) * (Batch, N, Fin) ) -> (Batch, N, Fin)
        weighted_x = x * attn_weights
        
        
        
        return weighted_x, attn_weights

class TokenAttention(nn.Module):
    """
    Token-level Attention Mechanism.
    
    This layer computes a weight for each token in the sequence and aggregates
    the token features into a single sentence/sequence vector. Handles variable
    sequence lengths via masking.
    
    Args:
        in_features (int): Dimensionality of input features per token.
        hidden_dim (int): Dimensionality of the internal attention scoring mechanism.
    """
    def __init__(self, in_features, hidden_dim=64):
        super(TokenAttention, self).__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, lengths=None):
        """
        Forward pass for Token Attention.

        Args:
            x (torch.Tensor): Input sequence (Batch, Max_Seq_Len, In_Features).
            lengths (torch.Tensor, optional): Valid lengths for each sequence (Batch,).

        Returns:
            out (torch.Tensor): Aggregated context vector (Batch, In_Features).
            attn_weights (torch.Tensor): Attention weights (Batch, Max_Seq_Len, 1).
        """
        if isinstance(x, tuple):
            x, _ = x
        # x: (B, T, F)
        B, T, _ = x.shape
        
        # Compute raw scores: (B, T, 1)
        scores = self.projection(x)
        
        # Masking padding tokens
        if lengths is not None:
            # Create mask: (B, T) where True means "is padding" (index >= length)
            # We want to set scores of padding tokens to -inf so softmax makes them 0
            mask_indices = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            len_expanded = lengths.unsqueeze(1).expand(B, T)
            mask = mask_indices >= len_expanded # (B, T)
            
            # (B, T, 1)
            scores = scores.masked_fill(mask.unsqueeze(-1), float('-inf'))
        
        # Normalize scores across time dimension
        attn_weights = F.softmax(scores, dim=1) # (B, T, 1) 
        # Note: all -inf become 0. If a sequence has length 0 (unlikely), it might be NaN, but usually len >= 1.
        
        # Weighted sum: (B, T, 1) * (B, T, F) -> (B, T, F)
        weighted_x = x * attn_weights
        
        # Sum across time: (B, F)
        
        return weighted_x, attn_weights

class EEG_GCN_v2(nn.Module):
    """
    EEG Graph Convolutional Network v2 with Hierarchical Attention.
    
    Architecture:
    1. Feature Extractor (MLP) applied per node.
    2. Graph Convolution Layers (GCN) to exchange information between EEG channels.
    3. ChannelAttention to aggregate information across channels into a single request/token vector.
    4. TokenAttention to aggregate information across tokens into a single sequence vector.
    5. Classifier to predict the subject/class.
    """
    def __init__(self, num_nodes, input_time_length, num_classes=13, hidden_dim=64, channel_attention_layers=2, token_attention_layers=2, use_adversarial=True, num_subjects=12):
        """
        Args:
            num_nodes: Number of EEG channels (nodes).
            input_time_length: Feature dimension (F) per channel per token.
            num_classes: Number of subject classes.
            hidden_dim: Internal hidden dimension size.
        """
        super(EEG_GCN_v2, self).__init__()
        
        self.num_nodes = num_nodes
        self.input_dim = input_time_length
        self.hidden_dim = hidden_dim
        self.use_adversarial = use_adversarial
        # 1. Feature Extractor per node
        # Maps raw input features to hidden space
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_time_length, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # 2. Graph Convolution Layers
        # Exchange info between neighbors
        
        self.gc1 = GraphConv(hidden_dim, hidden_dim)
        self.gc2 = GraphConv(hidden_dim, hidden_dim)
        
        # 3. Channel Attention
        self.channel_attn = nn.ModuleList(
            [ChannelAttention(hidden_dim, hidden_dim) for _ in range(channel_attention_layers)]
        )
        # 4. Token Attention
        # Collapse Time dimension: (T, H) -> (H)
        self.token_attn = nn.ModuleList(
            [TokenAttention(hidden_dim*num_nodes, hidden_dim*num_nodes) for _ in range(token_attention_layers)]
        )
        
        self.features = nn.Linear(hidden_dim*num_nodes, 32)
        # 5. Classifier
        self.classifier = nn.Sequential(
            self.features,
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
        if self.use_adversarial:
            self.adversarial = nn.Sequential(
                self.features,
                nn.ReLU(),
                GradientReversal(alpha=0.5),
                nn.Linear(32, num_subjects),
            )

    def forward(self, x, adj, lengths=None):
        """
        Forward Pass.
        
        Args:
            x: EEG Data (Batch, Tokens, Nodes, Features) (B, T, N, F)
            adj: Adjacency Matrix (Nodes, Nodes) or (B, N, N)
            lengths: Valid token lengths per batch (B,)
            
        Returns:
            logits: (Batch, Num_Classes)
        """
        # x: (B, T, N, F)
        B, T, N, _F = x.shape
        
        # --- Step 1: Fold Batch and Time for Node-wise processing ---
        # We treat each token in the batch as an independent graph sample initially
        x_reshaped = x.view(B * T, N, _F) # (B*T, N, F)
        
        # --- Step 2: Feature Extraction ---
        # Apply MLP to each node's features
        out = self.feature_extractor(x_reshaped) # (B*T, N, H)
        
        # --- Step 3: Graph convolutions ---
        # Mix information based on adjacency
        out = F.relu(self.gc1(out, adj))
        out = F.dropout(out, 0.5, training=self.training)
        out = F.relu(self.gc2(out, adj)) # (B*T, N, H)
        
        # --- Step 4: Channel Attention (Node Aggregation) ---
        # Aggregate N nodes into 1 vector per token
        # node_out: (B*T, H)
        # node_weights: (B*T, N, 1)
        for layer in self.channel_attn:
            out, _ = layer(out)
            
        # --- Step 5: Unfold back to Sequence ---
        # Restore (B, T) structure
        sequence_out = out.view(B, T, -1) # (B, T, H)
        
        # --- Step 6: Token Attention (Sequence Aggregation) ---
        # Aggregate T tokens into 1 vector per batch item
        # sent_out: (B, H)
        # token_weights: (B, T, 1)
        for layer in self.token_attn:
            sequence_out, _ = layer(sequence_out, lengths=lengths)
        
        # --- Step 7: Classification ---
        sequence_out = sequence_out.sum(dim=1) / lengths.unsqueeze(-1)
        logits = self.classifier(sequence_out) # (B, Num_Classes)
        if self.use_adversarial:
            subject = self.adversarial(sequence_out) # (B, Num_Subjects)
            return logits, subject
        return logits, logits
