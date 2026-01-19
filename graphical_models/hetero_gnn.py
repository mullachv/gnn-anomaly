"""
Heterogeneous Graph Neural Network model for anomaly detection.
"""
import torch
from torch.nn import functional as F
from torch_geometric.nn import Linear, HeteroConv, SAGEConv


class HeteroGNN(torch.nn.Module):
    """
    Heterogeneous Graph Neural Network for flow anomaly detection.
    
    The model uses a bipartite graph with:
    - Host nodes: Represent network hosts (IP addresses)
    - Flow nodes: Represent network flows (connections)
    - Edges: Connect hosts to flows (bidirectional)
    """
    
    def __init__(self, dim_h, dim_out, num_layers):
        """
        Initialize HeteroGNN model.
        
        Args:
            dim_h: Hidden dimension size
            dim_out: Output dimension (number of classes)
            num_layers: Number of graph convolution layers
        """
        super().__init__()
        
        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                ('host', 'to', 'flow'): SAGEConv((-1, -1), dim_h, add_self_loops=False),
                ('flow', 'to', 'host'): SAGEConv((-1, -1), dim_h, add_self_loops=False),
            }, aggr='sum')
            self.convs.append(conv)
        
        self.lin = Linear(dim_h, dim_out)
    
    def forward(self, x_dict, edge_index_dict):
        """
        Forward pass through the model.
        
        Args:
            x_dict: Dictionary of node features {'host': tensor, 'flow': tensor}
            edge_index_dict: Dictionary of edge indices
            
        Returns:
            Output logits for flow nodes [num_flows, dim_out]
        """
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}
        return self.lin(x_dict['flow'])
