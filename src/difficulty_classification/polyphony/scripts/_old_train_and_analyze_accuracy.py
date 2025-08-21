from collections import defaultdict
from typing import Literal

import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from src.difficulty_classification.polyphony.util.model import _old_train as model_training_util
from src.difficulty_classification.polyphony.util.model import predict as model_prediction_util
from src.difficulty_classification.polyphony.util.data import loader as data_loader_util


def accuracy_analysis(use_henle_rating=False, num_repeats=5, dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd',
                      model_type: Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LinReg'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)
    feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]
    feature_columns = feature_dataframe.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title',
         # 'left_chord_2_ratio',
         # 'right_chord_2_ratio',
         # 'left_chord_3_ratio', 'right_chord_3_ratio',
         # 'left_chord_4_ratio', 'right_chord_4_ratio',
         # 'left_chord_5_ratio', 'right_chord_5_ratio',
         # 'left_chord_all_ratio',
         # 'right_chord_all_ratio',
         # 'left_chord_switch_ratio',  # These hurt accuracy
         # 'right_chord_switch_ratio',  # These hurt accuracy
         # 'non_simultaneous_onset_ratio',
         # 'alternation_ratio',
         # 'hand_independence_index',
         # 'left_chord_2_time_ratio',
         # 'right_chord_2_time_ratio',
         # 'left_chord_3_time_ratio',
         # 'right_chord_3_time_ratio',
         # 'left_chord_4_time_ratio',
         # 'right_chord_4_time_ratio',
         # 'left_chord_5_time_ratio',
         # 'right_chord_5_time_ratio',
         # 'left_chord_all_time_ratio',
         # 'right_chord_all_time_ratio',
         ]).dropna()

    # 3-class MKD/RF
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_3_ratio', 'right_chord_all_ratio',
    #                    'right_chord_all_time_ratio']

    # 3-class MKD/XGB
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio',
    #                    'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio',
    #                    'right_chord_4_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']

    # 9-class combined/RF
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio',
    #                    'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio',
    #                    'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio',
    #                    'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio']

    # 9-class combined/XGB
    # feature_columns = ['left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_time_ratio',
    #                    'right_chord_2_time_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio',
    #                    'right_chord_5_time_ratio', 'right_chord_all_time_ratio']

    # 9-class mkd/XGB
    # feature_columns = ['left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_all_ratio',
    #                    'right_chord_all_time_ratio']

    # 9-class cipi/XGB
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio',
    #                    'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_3_time_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio',
    #                    'right_chord_all_ratio', 'right_chord_all_time_ratio']

    # 9-class mkd/RF
    # feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_all_ratio',
    #                    'left_chord_all_time_ratio', 'right_chord_2_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_all_ratio',
    #                    'right_chord_all_time_ratio']

    # 9-class cipi/RF
    # feature_columns = ['left_chord_3_time_ratio', 'left_chord_4_time_ratio', 'right_chord_2_time_ratio',
    #                    'right_chord_4_time_ratio']

    X = feature_dataframe[feature_columns]
    if use_henle_rating:
        y = feature_dataframe['henle_rating']
    elif dataset == 'mkd':
        y = feature_dataframe['mkd_rating']
    else:
        raise Exception('Cannot have `use_henle_rating`=False and `dataset`!="mkd"')

    kf = KFold(n_splits=10, shuffle=True)

    all_repetition_accuracies = []
    all_repetition_balanced_accuracies = []
    all_repetition_maes = []
    all_repetition_mses = []

    label_accuracies = defaultdict(list)
    per_label_errors = defaultdict(lambda: {'mae': [], 'mse': []})

    for repeat_num in range(num_repeats):
        print(f'Repeat {repeat_num + 1}/{num_repeats}')
        accuracy_scores = []
        balanced_accuracy_scores = []
        mae_scores = []
        mse_scores = []

        all_y_test = []
        all_y_pred = []

        for fold_num, (train_index, test_index) in enumerate(kf.split(X)):
            print(f'  Fold: {fold_num}')
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            pipeline = model_training_util.train_model(X_train=X_train, y_train=y_train, model_type=model_type,
                                                       save_to_disk=False)
            y_pred = model_prediction_util.get_predictions_from_X(X_test, pipeline, discrete=True,
                                                                  use_henle_rating=use_henle_rating)

            all_y_test.extend(y_test)
            all_y_pred.extend(y_pred)

            accuracy_scores.append(np.mean(y_pred == y_test))
            balanced_accuracy_scores.append(balanced_accuracy_score(y_test, y_pred))
            mae_scores.append(mean_absolute_error(y_test, y_pred))
            mse_scores.append(mean_squared_error(y_test, y_pred))

        all_repetition_accuracies.append(np.mean(accuracy_scores))
        all_repetition_balanced_accuracies.append(np.mean(balanced_accuracy_scores))
        all_repetition_maes.append(np.mean(mae_scores))
        all_repetition_mses.append(np.mean(mse_scores))

        report = classification_report(all_y_test, all_y_pred, output_dict=True, zero_division=0)
        for label, stats in report.items():
            if isinstance(stats, dict) and 'precision' in stats:
                label_accuracies[label].append(stats['precision'])

        # Compute per-label MAE and MSE
        all_y_test = np.array(all_y_test)
        all_y_pred = np.array(all_y_pred)
        unique_labels = np.unique(all_y_test)
        for label in unique_labels:
            mask = all_y_test == label
            if np.any(mask):
                per_label_errors[int(label)]['mae'].append(mean_absolute_error(all_y_test[mask], all_y_pred[mask]))
                per_label_errors[int(label)]['mse'].append(mean_squared_error(all_y_test[mask], all_y_pred[mask]))

    print(f'Average Accuracy Across All Repeats: {np.mean(all_repetition_accuracies):.4f}')
    print(f'Average Balanced Accuracy Across All Repeats: {np.mean(all_repetition_balanced_accuracies):.4f}')
    print(f'Average MAE Across All Repeats: {np.mean(all_repetition_maes):.4f}')
    print(f'Average MSE Across All Repeats: {np.mean(all_repetition_mses):.4f}')

    print("\nPrecision per label")
    for label, accuracies in label_accuracies.items():
        print(f"Label {label}: Avg = {np.mean(accuracies):.4f}, Std = {np.std(accuracies):.4f}")

    print("\nPer-label MAE and MSE:")
    for label, errors in sorted(per_label_errors.items()):
        avg_mae = np.mean(errors['mae'])
        avg_mse = np.mean(errors['mse'])
        print(f"Label {label}: MAE = {avg_mae:.4f}, MSE = {avg_mse:.4f}")


if __name__ == '__main__':
    accuracy_analysis(use_henle_rating=True, num_repeats=5, dataset='combined', model_type='XGB')

    print()
    labels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
    n = len(labels)

    expected_mae = {}
    expected_mse = {}

    for y_true in labels:
        mae = np.mean(np.abs(y_true - labels))
        mse = np.mean((y_true - labels) ** 2)
        expected_mae[y_true] = mae
        expected_mse[y_true] = mse

    print("Expected MAE per label (random classifier):")
    for label in labels:
        print(f"  Label {label}: MAE = {expected_mae[label]:.3f}, MSE = {expected_mse[label]:.3f}")

