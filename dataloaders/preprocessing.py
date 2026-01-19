"""
Data preprocessing functions for CIDDS-001 dataset.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer


def load_data(filepath):
    """Load the CIDDS-001 dataset from CSV file."""
    df = pd.read_csv(filepath, low_memory=False)
    return df


def clean_data(df):
    """Remove unnecessary columns and clean attack types."""
    df = df.drop(columns=['Src Pt', 'Dst Pt', 'Flows', 'Tos', 'class', 'attackID', 'attackDescription'])
    df['attackType'] = df['attackType'].replace('---', 'benign')
    df['Date first seen'] = pd.to_datetime(df['Date first seen'])
    return df


def extract_temporal_features(df):
    """Extract weekday and daytime features from timestamp."""
    df['weekday'] = df['Date first seen'].dt.weekday
    df = pd.get_dummies(df, columns=['weekday']).rename(columns={
        'weekday_0': 'Monday',
        'weekday_1': 'Tuesday',
        'weekday_2': 'Wednesday',
        'weekday_3': 'Thursday',
        'weekday_4': 'Friday',
        'weekday_5': 'Saturday',
        'weekday_6': 'Sunday',
    })
    df['daytime'] = (df['Date first seen'].dt.second + 
                     df['Date first seen'].dt.minute * 60 + 
                     df['Date first seen'].dt.hour * 60 * 60) / (24 * 60 * 60)
    return df


def one_hot_flags(flags_string):
    """Convert TCP flags string to one-hot encoding."""
    return [1 if char1 == char2 else 0 for char1, char2 in zip('APRSF', flags_string[1:])]


def extract_flag_features(df):
    """Extract TCP flag features (ACK, PSH, RST, SYN, FIN)."""
    df = df.reset_index(drop=True)
    ohe_flags = df['Flags'].apply(one_hot_flags).to_list()
    df[['ACK', 'PSH', 'RST', 'SYN', 'FIN']] = pd.DataFrame(ohe_flags, columns=['ACK', 'PSH', 'RST', 'SYN', 'FIN'])
    df = df.drop(columns=['Date first seen', 'Flags'])
    return df


def extract_ip_bits(df, ip_column, prefix):
    """Extract binary bit features from IP address."""
    temp = pd.DataFrame()
    temp['IP'] = df[ip_column].astype(str)
    temp['IP'][~temp['IP'].str.contains(r'\d{1,3}\.', regex=True)] = '0.0.0.0'
    temp = temp['IP'].str.split('.', expand=True).rename(columns={2: 'ip3', 3: 'ip4'}).astype(int)[['ip3', 'ip4']]
    temp['ip_binary'] = (temp['ip3'].apply(lambda x: format(x, "b").zfill(8)) + 
                         temp['ip4'].apply(lambda x: format(x, "b").zfill(8)))
    ip_bits_df = (temp['ip_binary'].str.split('', expand=True)
                  .drop(columns=[0, 17])
                  .rename(columns=dict(enumerate([f'{prefix}_{i}' for i in range(17)])))
                  .astype('int32'))
    return ip_bits_df


def extract_ip_features(df):
    """Extract IP address bit features for source and destination."""
    # Source IP features
    src_ip_bits = extract_ip_bits(df, 'Src IP Addr', 'ipsrc')
    df = df.join(src_ip_bits)
    
    # Destination IP features
    dst_ip_bits = extract_ip_bits(df, 'Dst IP Addr', 'ipdst')
    df = df.join(dst_ip_bits)
    
    return df


def clean_bytes_column(df):
    """Clean and convert Bytes column to numeric."""
    m_index = df[pd.to_numeric(df['Bytes'], errors='coerce').isnull() == True].index
    if len(m_index) > 0:
        df.loc[m_index, 'Bytes'] = df.loc[m_index, 'Bytes'].apply(
            lambda x: 10e6 * float(x.strip().split()[0])
        )
    df['Bytes'] = pd.to_numeric(df['Bytes'], errors='coerce', downcast='integer')
    return df


def encode_categorical_features(df):
    """One-hot encode Protocol and attackType columns."""
    df = pd.get_dummies(df, prefix='', prefix_sep='', columns=['Proto', 'attackType'])
    return df


def split_data(df, labels, test_size=0.2, val_size=0.5, random_state=0):
    """Split data into train, validation, and test sets."""
    df_train, df_test = train_test_split(
        df, random_state=random_state, test_size=test_size, stratify=df[labels]
    )
    df_val, df_test = train_test_split(
        df_test, random_state=random_state, test_size=val_size, stratify=df_test[labels]
    )
    return df_train, df_val, df_test


def scale_numeric_features(df_train, df_val, df_test, numeric_cols):
    """Apply PowerTransformer to numeric features."""
    scaler = PowerTransformer()
    df_train[numeric_cols] = scaler.fit_transform(df_train[numeric_cols])
    df_val[numeric_cols] = scaler.transform(df_val[numeric_cols])
    df_test[numeric_cols] = scaler.transform(df_test[numeric_cols])
    return df_train, df_val, df_test, scaler


def preprocess_pipeline(filepath, labels, test_size=0.2, val_size=0.5, random_state=0):
    """
    Complete preprocessing pipeline.
    
    Args:
        filepath: Path to CSV file
        labels: List of label column names
        test_size: Proportion of data for test set
        val_size: Proportion of test data for validation
        random_state: Random seed
        
    Returns:
        df_train, df_val, df_test: Preprocessed dataframes
        scaler: Fitted PowerTransformer
    """
    # Load and clean
    df = load_data(filepath)
    df = clean_data(df)
    
    # Feature extraction
    df = extract_temporal_features(df)
    df = extract_flag_features(df)
    df = extract_ip_features(df)
    df = clean_bytes_column(df)
    df = encode_categorical_features(df)
    
    # Split data
    df_train, df_val, df_test = split_data(df, labels, test_size, val_size, random_state)
    
    # Scale numeric features
    numeric_cols = ['Duration', 'Packets', 'Bytes']
    df_train, df_val, df_test, scaler = scale_numeric_features(
        df_train, df_val, df_test, numeric_cols
    )
    
    return df_train, df_val, df_test, scaler
