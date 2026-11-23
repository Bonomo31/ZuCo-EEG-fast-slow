import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConv(nn.Module):
    """
    Simple Graph Convolutional Layer: H' = A * H * W
    Where A is the normalized adjacency matrix.
    """
    def __init__(self, in_features, out_features):
        super(GraphConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Args:
            x: Node features (Batch, Nodes, In_Features)
            adj: Normalized Adjacency Matrix (Nodes, Nodes) or (Batch, Nodes, Nodes)
        Returns:
            out: (Batch, Nodes, Out_Features)
        """
        # x is (Batch, N, Fin)
        # Support = x * W -> (Batch, N, Fout)
        support = torch.matmul(x, self.weight)
        
        # Output = A * Support
        # If adj is (N, N), we broadcast.
        if adj.dim() == 2:
            output = torch.matmul(adj, support)
        else:
            output = torch.bmm(adj, support)
            
        return output + self.bias

class EEG_GCN(nn.Module):
    def __init__(self, num_nodes, input_time_length, num_classes=13, hidden_dim=64):
        """
        Args:
            num_nodes: Number of EEG channels (nodes).
            input_time_length: Feature dimension (F) per channel per token.
            num_classes: Number of subject classes.
        """
        super(EEG_GCN, self).__init__()
        
        # Feature Extractor per node
        # Linear layer mapping Features -> Hidden
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_time_length, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # Graph Convolution Layers
        self.gc1 = GraphConv(hidden_dim, hidden_dim)
        self.gc2 = GraphConv(hidden_dim, hidden_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x, adj, lengths=None):
        """
        Args:
            x: EEG Data (Batch, Tokens, Nodes, Features) (B, T, N, F)
            adj: Adjacency Matrix (Nodes, Nodes)
            lengths: Valid token lengths per batch (B,)
        """
        # x: (B, T, N, F)
        B, T, N, _F = x.shape
        
        # 1. Fold Batch and Time: (B*T, N, F)
        x = x.view(B * T, N, _F)
        
        # 2. Feature Extraction: (B*T, N, Hidden)
        out = self.feature_extractor(x) 
        
        # 3. Graph Convolutions: (B*T, N, Hidden)
        out = F.relu(self.gc1(out, adj))
        out = F.dropout(out, 0.5, training=self.training)
        out = F.relu(self.gc2(out, adj))
        
        # 4. Pooling Nodes (Global Average Pooling): (B*T, Hidden)
        out = torch.mean(out, dim=1)
        
        # 5. Unfold back to Sequence: (B, T, Hidden)
        out = out.view(B, T, -1)
        
        # 6. Pooling Tokens (Sequence Aggregation)
        if lengths is not None:
            # Create mask (B, T)
            mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None]
            mask = mask.float().unsqueeze(-1) # (B, T, 1)
            
            # Sum valid tokens
            masked_out = out * mask
            sum_out = torch.sum(masked_out, dim=1) # (B, Hidden)
            
            # Divide by lengths to get mean
            # Avoid div by zero
            # clamp lengths
            len_float = lengths.float().unsqueeze(-1).clamp(min=1)
            final_embedding = sum_out / len_float
        else:
            # Simple mean if no lengths provided (implies no padding or standard mean)
            final_embedding = torch.mean(out, dim=1)
        
        # 7. Classification
        logits = self.classifier(final_embedding)
        
        return logits
