import einops
import torch.nn as nn
import torch.nn.functional as F

from models.gnn_v3 import AdaptiveGraphConv


class BrainFormer(nn.Module):
    def __init__(self, C, N, Tw, E, A_fixed, M_fixed):
        super().__init__()
        # E = Dimensionalidad del estado (emb_dim)
        
        # ETAPA 1: CORRECCIÓN DE ELECTRODOS (Canales C)
        # In_features=1 (el valor del EEG), Out_features=E
        self.gcn_channels = AdaptiveGraphConv(1, E, C)
        self.register_buffer('A_fixed', A_fixed.detach().clone()) # Matriz distancias electrodos
        
        # ETAPA 2: PROYECCIÓN A ÁREAS CEREBRALES (C -> N)
        # Reducimos la dimensión espacial de canales a áreas
        self.projection = nn.Linear(C, N)
        
        # ETAPA 3: DINÁMICA CEREBRAL (Áreas N)
        self.gcn_areas = AdaptiveGraphConv(E, E, N)
        self.register_buffer('M_fixed', M_fixed.detach().clone()) # Matriz distancias áreas (sujeto)
        
        # ETAPA 4: TEMPORAL (Transformer)
        # La entrada será (N * E) por cada paso de tiempo
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=N*E, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        
        # SALIDA: Clasificador
        self.classifier = nn.Linear(N*E, 2)
        

    def forward(self, x):
        B, W, C, Tw = x.shape
        
        # --- ESPACIAL (GCN) ---
        # Preparar para GCN: (B*W*Tw, C, 1)
        x = einops.rearrange(x, "b w c tw -> (b w tw) c 1")
        
        
        # Corregir posicionamiento de electrodos (A)
        x = F.relu(self.gcn_channels(x, self.A_fixed)) # (B*W*Tw, C, E)
        
        # Proyectar a N áreas: Transponemos para que Linear actúe sobre C
        x = einops.rearrange(x, "b c e -> b e c") # where b = B*W*Tw
        x = self.projection(x) # (B*W*Tw, E, N)
        x = einops.rearrange(x, "b e n -> b n e")
        
        
        # Estimar conectividad entre áreas (M)
        x = F.relu(self.gcn_areas(x, self.M_fixed)) # (B*W*Tw, N, E)
        
        # --- TEMPORAL (Transformer) ---
        # Reconstruir la secuencia temporal: (B*W, Tw, N*E)

        x = x.reshape(B * W, Tw, -1) 
        
        # El Transformer analiza la "velocidad" de los cambios en el tiempo
        x = self.transformer(x)
        
        # Pooling temporal: tomamos la media de la ventana o el último estado
        x = x.mean(dim=1) # (B*W, N*E)
        
        # Clasificación final
        out = self.classifier(x)
        return out.reshape(B, W, 2).mean(dim=1)
        