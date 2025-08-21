import os
from typing import Literal

import pandas as pd

def get_mkd_df():
    features_file_path = '../../resources/datasets/misc_features_mkd.csv'
    features_file_path = os.path.join(os.path.dirname(__file__), features_file_path)
    return pd.read_csv(features_file_path, sep=";", index_col='id', dtype={'id': str}).dropna()

def get_cipi_df():
    features_file_path = '../../resources/datasets/misc_features_cipi.csv'
    features_file_path = os.path.join(os.path.dirname(__file__), features_file_path)
    return pd.read_csv(features_file_path, sep="~", index_col='id').dropna()

def get_combined_df():
    df1 = get_mkd_df()
    df2 = get_cipi_df()

    # Ensure the index types are the same.
    df1.index = df1.index.astype(str)
    df2.index = df2.index.astype(str)

    df_concat = pd.concat([df1, df2], axis=0)  # axis=0 for vertical concatenation
    return df_concat

def get_df(dataset: Literal["mkd", "cipi", "combined"] = "mkd"):
    if dataset == "mkd":
        return get_mkd_df()
    elif dataset == "cipi":
        return get_cipi_df()
    else:
        return get_combined_df()
