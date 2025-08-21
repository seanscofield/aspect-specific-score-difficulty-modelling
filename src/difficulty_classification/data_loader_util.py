import os
from typing import Literal

import pandas as pd

def get_mkd_df():
    polyphony_features_file_path = 'polyphony/resources/datasets/polyphony_features_mkd.csv'
    polyphony_features_file_path = os.path.join(os.path.dirname(__file__), polyphony_features_file_path)
    playing_speed_features_file_path = 'playing_speed/resources/datasets/playing_speed_features_mkd.csv'
    playing_speed_features_file_path = os.path.join(os.path.dirname(__file__), playing_speed_features_file_path)
    fingering_features_file_path = 'fingering/resources/datasets/fingering_features_mkd.csv'
    fingering_features_file_path = os.path.join(os.path.dirname(__file__), fingering_features_file_path)
    misc_features_file_path = 'miscellaneous_features/resources/datasets/misc_features_mkd.csv'
    misc_features_file_path = os.path.join(os.path.dirname(__file__), misc_features_file_path)

    df1 = pd.read_csv(fingering_features_file_path, sep=";", index_col='id')
    df2 = pd.read_csv(playing_speed_features_file_path, sep=";", index_col='id')
    df3 = pd.read_csv(polyphony_features_file_path, sep=";", index_col='id')
    # df4 = pd.read_csv(misc_features_file_path, sep=";", index_col='id')

    # Define suffixes for overlapping columns
    suffix1 = "_fingering"  # Suffix for df1 columns
    suffix2 = "_speed"  # Suffix for df2 columns

    df_merged = pd.merge(df1, df2, on=["id", "title", 'mkd_rating', 'henle_rating'], how="inner",
                         suffixes=(suffix1, suffix2)).dropna()
    df_merged = pd.merge(df_merged, df3, on=["id", "title", 'mkd_rating', 'henle_rating'], how="inner",
                         suffixes=(suffix1, suffix2)).dropna()
    # df_merged = pd.merge(df_merged, df4, on=["id", "title", 'mkd_rating', 'henle_rating'], how="inner",
    #                      suffixes=(suffix1, suffix2)).dropna()
    return df_merged

def get_cipi_df():
    polyphony_features_file_path = 'polyphony/resources/datasets/polyphony_features_cipi.csv'
    polyphony_features_file_path = os.path.join(os.path.dirname(__file__), polyphony_features_file_path)
    playing_speed_features_file_path = 'playing_speed/resources/datasets/playing_speed_features_cipi.csv'
    playing_speed_features_file_path = os.path.join(os.path.dirname(__file__), playing_speed_features_file_path)
    fingering_features_file_path = 'fingering/resources/datasets/fingering_features_cipi.csv'
    fingering_features_file_path = os.path.join(os.path.dirname(__file__), fingering_features_file_path)
    misc_features_file_path = 'miscellaneous_features/resources/datasets/misc_features_cipi.csv'
    misc_features_file_path = os.path.join(os.path.dirname(__file__), misc_features_file_path)

    df1 = pd.read_csv(fingering_features_file_path, sep="~", index_col='id')
    df2 = pd.read_csv(playing_speed_features_file_path, sep="~", index_col='id')
    df3 = pd.read_csv(polyphony_features_file_path, sep="~", index_col='id')
    df4 = pd.read_csv(misc_features_file_path, sep="~", index_col='id')

    # Define suffixes for overlapping columns
    suffix1 = "_fingering"  # Suffix for df1 columns
    suffix2 = "_speed"  # Suffix for df2 columns

    df_merged = pd.merge(df1, df2, on=["id", "title", 'henle_rating'], how="inner",
                         suffixes=(suffix1, suffix2)).dropna()
    df_merged = pd.merge(df_merged, df3, on=["id", "title", 'henle_rating'], how="inner",
                         suffixes=(suffix1, suffix2)).dropna()
    df_merged = pd.merge(df_merged, df4, on=["id", "title", 'henle_rating'], how="inner",
                         suffixes=(suffix1, suffix2)).dropna()
    return df_merged

def get_combined_df():
    df1 = get_mkd_df()
    df2 = get_cipi_df()

    # Ensure the index types are the same
    df1.index = df1.index.astype(str)
    df2.index = df2.index.astype(str)
    df_concat = pd.concat([df1, df2], axis=0)
    return df_concat

def get_df(dataset: Literal["mkd", "cipi", "combined"] = "mkd"):
    if dataset == "mkd":
        return get_mkd_df()
    elif dataset == "cipi":
        return get_cipi_df()
    else:
        return get_combined_df()
