from collections import defaultdict
import json
import os
from typing import Literal

import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, mean_absolute_error, mean_squared_error

from src.difficulty_classification.polyphony.util.model import predict as model_prediction_util
from src.difficulty_classification.polyphony.util.model import train as model_training_util
from src.difficulty_classification.polyphony.util.data import loader as data_loader_util


def load_json_ids(path):
    with open(path) as f:
        return set(json.load(f))

def accuracy_analysis(use_henle_rating=False, num_repeats=5,
                      dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd',
                      model_type: Literal['RF', 'XGB'] = 'RF'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)
    feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]  # drop constant columns

    mkd_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_mkd.json")
    cipi_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_cipi.json")
    combined_ids_to_exclude = mkd_ids_to_exclude | cipi_ids_to_exclude

    # remove scores that are in our exclusion list
    feature_dataframe = feature_dataframe[~feature_dataframe.index.astype(str).isin(combined_ids_to_exclude)]

    # set feature columns
    feature_columns = feature_dataframe.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title']
    ).dropna()

    # mkd 3-class rf
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_3_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']
    #
    # # mkd 3-class xgb
    feature_columns = ['left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']
    #
    # # mkd 9-class rf
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']
    #
    # # mkd 9-class xgb
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']

    # cipi 9-class rf
    # feature_columns = ['left_chord_2_ratio', 'left_chord_3_ratio', 'left_chord_4_time_ratio', 'left_chord_all_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_4_time_ratio', 'right_chord_all_time_ratio']

    # cipi 9-class xgb
    # feature_columns = ['left_chord_2_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio']

    # # combined 9-class rf
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']
    #
    # # combined 9-class xgb
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']

    # select proper labels
    if use_henle_rating:
        y = feature_dataframe['henle_rating']
    elif dataset == 'mkd':
        y = feature_dataframe['mkd_rating']
    else:
        raise Exception('Cannot have `use_henle_rating`=False and `dataset`!="mkd"')

    X = feature_dataframe[feature_columns]

    all_repetition_accuracies = []
    all_repetition_balanced_accuracies = []
    all_repetition_maes = []
    all_repetition_mses = []

    label_accuracies = defaultdict(list)
    per_label_errors = defaultdict(lambda: {'mae': [], 'mse': []})

    if dataset == 'mkd':
        split_folder = 'mkd_9_class' if use_henle_rating else 'mkd_3_class'
    else:
        split_folder = dataset  # 'cipi' or 'combined'

    split_dir = os.path.join("../../../../resources", "score_datasets", "test_splits", split_folder)

    for repeat_num in range(num_repeats):
        print(f"Repeat {repeat_num + 1}/{num_repeats}")
        split_filename = f"split_{repeat_num}.json"
        test_json_path = os.path.join(split_dir, split_filename)

        with open(test_json_path) as f:
            test_ids = set(json.load(f))

        # create train and test split by looking at our set of test ids
        X_test = X.loc[X.index.astype(str).isin(test_ids)]
        y_test = y.loc[y.index.astype(str).isin(test_ids)]
        X_train = X.drop(X_test.index)
        y_train = y.drop(y_test.index)

        pipeline = model_training_util.train_model(X_train=X_train, y_train=y_train, model_type=model_type,
                                                   save_to_disk=False)
        y_pred = model_prediction_util.get_predictions_from_X(X_test, pipeline, discrete=True,
                                                              use_henle_rating=use_henle_rating)

        accuracy = np.mean(y_pred == y_test)
        balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        all_repetition_accuracies.append(accuracy)
        all_repetition_balanced_accuracies.append(balanced_accuracy)
        all_repetition_maes.append(mae)
        all_repetition_mses.append(mse)

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        for label, stats in report.items():
            if isinstance(stats, dict) and 'precision' in stats:
                label_accuracies[label].append(stats['precision'])

        # calculate per-label MAE & MSE
        y_test_np = np.array(y_test)
        y_pred_np = np.array(y_pred)
        unique_labels = np.unique(y_test_np)
        for label in unique_labels:
            mask = y_test_np == label
            if np.any(mask):
                per_label_errors[int(label)]['mae'].append(mean_absolute_error(y_test_np[mask], y_pred_np[mask]))
                per_label_errors[int(label)]['mse'].append(mean_squared_error(y_test_np[mask], y_pred_np[mask]))

    print(f'Average Accuracy Across All Repeats: {np.mean(all_repetition_accuracies):.4f}')
    print(f'Average Balanced Accuracy Across All Repeats: {np.mean(all_repetition_balanced_accuracies):.4f}')
    print(f'Average MAE Across All Repeats: {np.mean(all_repetition_maes):.4f}')
    print(f'Average MSE Across All Repeats: {np.mean(all_repetition_mses):.4f}')

    print()
    print("Precision per label")
    for label, accuracies in label_accuracies.items():
        print(f"Label {label}: Avg = {np.mean(accuracies):.4f}, Std = {np.std(accuracies):.4f}")

    print()
    print("Per-label MAE and MSE:")
    for label, errors in sorted(per_label_errors.items()):
        avg_mae = np.mean(errors['mae'])
        avg_mse = np.mean(errors['mse'])
        print(f"Label {label}: MAE = {avg_mae:.4f}, MSE = {avg_mse:.4f}")


if __name__ == '__main__':
    accuracy_analysis(use_henle_rating=False, num_repeats=1, dataset='mkd', model_type='XGB')
