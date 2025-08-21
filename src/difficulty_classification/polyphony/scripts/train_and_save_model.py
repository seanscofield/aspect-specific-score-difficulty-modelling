import json
from typing import Literal

from src.difficulty_classification.polyphony.util.data import loader as data_loader_util
from src.difficulty_classification.polyphony.util.model import train as model_training_util


def load_json_ids(path):
    with open(path) as f:
        return set(json.load(f))

def train_model(use_henle_rating=False, dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd',
                model_type : Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LR', save_to_disk=False, overwrite=False):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)
    feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]

    mkd_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_mkd.json")
    cipi_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_cipi.json")
    combined_ids_to_exclude = mkd_ids_to_exclude | cipi_ids_to_exclude

    # remove scores that are in our exclusion list
    feature_dataframe = feature_dataframe[~feature_dataframe.index.astype(str).isin(combined_ids_to_exclude)]

    # Dynamically select all remaining feature columns
    feature_columns = feature_dataframe.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title',
         ]).dropna()

    feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']

    X_train = feature_dataframe[feature_columns]

    if use_henle_rating:
        y_train = feature_dataframe.loc[:, 'henle_rating']
    elif dataset == "mkd":
        y_train = feature_dataframe.loc[:, 'mkd_rating']
    else:
        raise Exception('Cannot have `use_henle_rating`=False and `dataset`!="mkd"')

    model_training_util.train_model(X_train=X_train, y_train=y_train, model_type=model_type, save_to_disk=save_to_disk,
                                    overwrite=overwrite)


if __name__ == '__main__':
    train_model(use_henle_rating=True, dataset='combined', model_type ='XGB', save_to_disk=True,
                overwrite=True)
