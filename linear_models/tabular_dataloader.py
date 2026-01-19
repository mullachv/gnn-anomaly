"""
Tabular dataloaders for linear models.
"""
import torch
import pandas as pd


def create_tabular_dataset(df, features_flow, labels,
                           src_host_features=None, dst_host_features=None):
    """
    Create a tabular dataset where each row is a flow enhanced with
    source and destination host attributes.
    """
    if src_host_features is None:
        src_host_features = [f'ipsrc_{i}' for i in range(1, 17)]
    if dst_host_features is None:
        dst_host_features = [f'ipdst_{i}' for i in range(1, 17)]

    flow_df = df[features_flow].copy()
    src_host_df = df[src_host_features].copy()
    dst_host_df = df[dst_host_features].copy()
    labels_df = df[labels].copy()

    flow_df.columns = [f'flow_{col}' for col in flow_df.columns]
    src_host_df.columns = [f'src_host_{i}' for i in range(1, 17)]
    dst_host_df.columns = [f'dst_host_{i}' for i in range(1, 17)]

    enhanced_df = pd.concat(
        [flow_df, src_host_df, dst_host_df, labels_df], axis=1
    )

    feature_cols = [col for col in enhanced_df.columns if col not in labels]
    enhanced_df[feature_cols] = enhanced_df[feature_cols].astype(float)
    enhanced_df[labels] = enhanced_df[labels].astype(float)

    return enhanced_df


def create_tabular_dataloader(df, labels, batch_size=1024, shuffle=True):
    """
    Create a DataLoader for tabular data.
    Returns (dataloader, feature_cols).
    """
    feature_cols = [col for col in df.columns if col not in labels]
    X = df[feature_cols].astype(float).values
    y = df[labels].astype(float).values

    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )

    return dataloader, feature_cols


def create_tabular_dataloaders(df_train, df_val, df_test,
                               features_flow, labels, batch_size=1024):
    """
    Create train/val/test dataloaders and return feature columns.
    """
    df_train_enhanced = create_tabular_dataset(df_train, features_flow, labels)
    df_val_enhanced = create_tabular_dataset(df_val, features_flow, labels)
    df_test_enhanced = create_tabular_dataset(df_test, features_flow, labels)

    train_loader, feature_cols = create_tabular_dataloader(
        df_train_enhanced, labels, batch_size=batch_size, shuffle=True
    )
    val_loader, _ = create_tabular_dataloader(
        df_val_enhanced, labels, batch_size=batch_size, shuffle=False
    )
    test_loader, _ = create_tabular_dataloader(
        df_test_enhanced, labels, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, feature_cols
