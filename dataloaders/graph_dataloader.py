"""
Graph dataloader functions for creating HeteroData graphs from tabular data.
"""
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import HeteroData


def get_connections(ip_map, src_ip, dst_ip):
    """
    Create edge connections between hosts and flows.
    
    Args:
        ip_map: Dictionary mapping IP addresses to host indices
        src_ip: Array of source IP addresses
        dst_ip: Array of destination IP addresses
        
    Returns:
        host_to_flow: Edge index tensor [2, num_edges] for (host -> flow) edges
        flow_to_host: Edge index tensor [2, num_edges] for (flow -> host) edges
    """
    src1 = [ip_map[ip] for ip in src_ip]
    src2 = [ip_map[ip] for ip in dst_ip]
    src = np.column_stack((src1, src2)).flatten()
    dst = list(range(len(src_ip)))
    dst = np.column_stack((dst, dst)).flatten()
    
    return torch.Tensor([src, dst]).int(), torch.Tensor([dst, src]).int()


def create_dataloader(df, features_host, features_flow, labels, 
                      batch_size=16, subgraph_size=1024):
    """
    Create a DataLoader for graph-based heterogeneous data.
    
    Args:
        df: DataFrame with preprocessed data
        features_host: List of host feature column names
        features_flow: List of flow feature column names
        labels: List of label column names
        batch_size: Batch size for DataLoader
        subgraph_size: Number of flows per subgraph
        
    Returns:
        DataLoader object
    """
    data = []
    n_subgraphs = len(df) // subgraph_size
    
    for i in range(1, n_subgraphs + 1):
        subgraph = df[(i-1)*subgraph_size:i*subgraph_size].copy()
        src_ip = subgraph['Src IP Addr'].to_numpy()
        dst_ip = subgraph['Dst IP Addr'].to_numpy()
        
        # Create IP to host index mapping
        unique_ips = np.unique(np.append(src_ip, dst_ip))
        ip_map = {ip: index for index, ip in enumerate(unique_ips)}
        
        # Create edges
        host_to_flow, flow_to_host = get_connections(ip_map, src_ip, dst_ip)
        
        # Create HeteroData batch
        batch = HeteroData()
        batch['host'].x = torch.Tensor(subgraph[features_host].to_numpy()).float()
        batch['flow'].x = torch.Tensor(subgraph[features_flow].astype(float).to_numpy()).float()
        batch['flow'].y = torch.Tensor(subgraph[labels].astype(float).to_numpy()).float()
        batch['host', 'flow'].edge_index = host_to_flow
        batch['flow', 'host'].edge_index = flow_to_host
        data.append(batch)
    
    return DataLoader(data, batch_size=batch_size)


def create_graph_dataloaders(df_train, df_val, df_test, 
                             features_host, features_flow, labels,
                             batch_size=16, subgraph_size=1024):
    """
    Create train, validation, and test dataloaders.
    
    Args:
        df_train: Training DataFrame
        df_val: Validation DataFrame
        df_test: Test DataFrame
        features_host: List of host feature column names
        features_flow: List of flow feature column names
        labels: List of label column names
        batch_size: Batch size for DataLoader
        subgraph_size: Number of flows per subgraph
        
    Returns:
        train_loader, val_loader, test_loader: DataLoader objects
    """
    train_loader = create_dataloader(
        df_train, features_host, features_flow, labels, batch_size, subgraph_size
    )
    val_loader = create_dataloader(
        df_val, features_host, features_flow, labels, batch_size, subgraph_size
    )
    test_loader = create_dataloader(
        df_test, features_host, features_flow, labels, batch_size, subgraph_size
    )
    
    return train_loader, val_loader, test_loader
