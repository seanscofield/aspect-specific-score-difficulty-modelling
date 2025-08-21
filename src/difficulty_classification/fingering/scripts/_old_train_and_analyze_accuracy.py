from collections import defaultdict
from typing import Literal

import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from src.difficulty_classification.fingering.util.data import loader as data_loader_util
from src.difficulty_classification.fingering.util.model import predict as model_prediction_util
from src.difficulty_classification.fingering.util.model import train as model_training_util


def accuracy_analysis(use_henle_rating=False, num_repeats=5, dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd',
                      model_type: Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LinReg'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)
    feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]
    feature_columns = feature_dataframe.columns.difference(['mkd_rating', 'henle_rating', 'id', 'title',
                                                            # 'left_0',
                                                            # 'left_5',
                                                            # 'left_25',
                                                            # # 'left_50',
                                                            # # 'left_75',
                                                            # 'left_95',
                                                            # # 'left_100',
                                                            # 'right_0',
                                                            # 'right_5',
                                                            # # 'right_25',
                                                            # # 'right_50',
                                                            # # 'right_75',
                                                            # # 'right_95',
                                                            # # 'right_100',
                                                            # # 'left_white_to_black_transition_ratio',
                                                            # # 'right_white_to_black_transition_ratio',
                                                            # # 'left_var',
                                                            # # 'right_var'
                                                            ]).dropna()

    # 3-class MKD/RF (with transition ratio features)
    # feature_columns = ['left_100', 'left_50', 'left_white_to_black_transition_ratio', 'right_100', 'right_50']

    # 3-class MKD/RF
    # feature_columns = ['left_100', 'left_50', 'right_100', 'right_50']

    # 3-class MKD/XGB
    # feature_columns = ['left_25', 'left_50', 'right_100', 'right_75']

    # 9-class combined/RF
    # feature_columns = ['left_100', 'left_25', 'left_50', 'left_75', 'left_95', 'left_var', 'right_100', 'right_25',
    #                    'right_50', 'right_75', 'right_95', 'right_var']

    # 9-class combined/XGB
    # feature_columns = ['left_100', 'left_25', 'left_50', 'left_75', 'left_95', 'left_var', 'right_100', 'right_25',
    #                    'right_50', 'right_75', 'right_95', 'right_var']

    # 9-class CIPI/RF
    # feature_columns = ['left_100', 'left_25', 'left_50', 'left_75', 'left_95', 'left_var', 'right_100', 'right_50',
    #                    'right_75', 'right_95', 'right_var']

    # 9-class CIPI/XGB
    # feature_columns = ['left_100', 'left_25', 'left_50', 'left_75', 'left_95', 'left_var', 'right_100', 'right_25',
    #                    'right_50', 'right_75', 'right_95', 'right_var']
    #
    # # 9-class MKD/RF
    # feature_columns = ['left_100', 'left_50', 'right_100', 'right_50', 'right_75']
    #
    # # 9-class MKD/XGB
    # feature_columns = ['left_100', 'right_100', 'right_75']
    #
    # # 9-class MKD/RF
    # feature_columns = ['left_100', 'left_50', 'right_100', 'right_50', 'right_75']

    X = feature_dataframe[feature_columns].values
    if use_henle_rating:
        y = feature_dataframe['henle_rating'].values
    elif dataset == 'mkd':
        y = feature_dataframe['mkd_rating'].values
    else:
        raise Exception("Cannot have `use_henle_rating`=False and `dataset`!='mkd'")

    kf = KFold(n_splits=10, shuffle=True)

    all_repetition_accs = []
    all_repetition_balanced_accs = []
    all_repetition_maes = []
    all_repetition_mses = []

    label_precisions = defaultdict(list)
    per_label_errors = defaultdict(lambda: {'mae': [], 'mse': []})

    for repeat_num in range(1, num_repeats + 1):
        print(f'Repeat {repeat_num} out of {num_repeats}')
        accuracy_scores = []
        balanced_acc_scores = []
        mae_scores = []
        mse_scores = []

        all_y_test = []
        all_y_pred = []

        for fold_num, (train_index, test_index) in enumerate(kf.split(X)):
            print(f'Fold: {fold_num}')
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]

            pipeline = model_training_util.train_model(X_train=X_train, y_train=y_train, model_type=model_type,
                                                       save_to_disk=False)

            y_pred = model_prediction_util.get_predictions_from_X(X_test, pipeline, discrete=True,
                                                                  use_henle_rating=use_henle_rating)
            all_y_test.extend(y_test)
            all_y_pred.extend(y_pred)

            accuracy_scores.append(np.mean(y_pred == y_test))
            balanced_acc_scores.append(balanced_accuracy_score(y_test, y_pred))
            mae_scores.append(mean_absolute_error(y_test, y_pred))
            mse_scores.append(mean_squared_error(y_test, y_pred))

        all_repetition_accs.append(np.mean(accuracy_scores))
        all_repetition_balanced_accs.append(np.mean(balanced_acc_scores))
        all_repetition_maes.append(np.mean(mae_scores))
        all_repetition_mses.append(np.mean(mse_scores))

        report = classification_report(all_y_test, all_y_pred, output_dict=True, zero_division=0)
        for label, stats in report.items():
            if isinstance(stats, dict) and 'precision' in stats:
                label_precisions[label].append(stats['precision'])

        # Compute per-label MAE & MSE
        all_y_test, all_y_pred, unique_labels = np.array(all_y_test), np.array(all_y_pred), np.unique(all_y_test)
        for label in unique_labels:
            mask = all_y_test == label
            if np.any(mask):
                per_label_errors[int(label)]['mae'].append(mean_absolute_error(all_y_test[mask], all_y_pred[mask]))
                per_label_errors[int(label)]['mse'].append(mean_squared_error(all_y_test[mask], all_y_pred[mask]))

    print(f'Avg accuracy across all repeats: {np.mean(all_repetition_accs):.4f}')
    print(f'Avg balanced acc acrross all repeats: {np.mean(all_repetition_balanced_accs):.4f}')
    print(f'Avg MAE across all repeats: {np.mean(all_repetition_maes):.4f}')
    print(f'Avg MSE across all Repeats: {np.mean(all_repetition_mses):.4f}')

    print()
    print('Precision per label:')
    for label, precisions in label_precisions.items():
        print(f'Label {label}: Avg = {np.mean(precisions):.4f}, Std Dev = {np.std(precisions):.4f}')

    print()
    print('Per-label MAE and MSE:')
    for label, errors in sorted(per_label_errors.items()):
        avg_mae, avg_mse = np.mean(errors['mae']), np.mean(errors['mse'])
        print(f'Label {label}: MAE = {avg_mae:.4f}, MSE = {avg_mse:.4f}')


if __name__ == '__main__':
    accuracy_analysis(use_henle_rating=True, num_repeats=30, dataset='cipi', model_type='XGB')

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

    print('Expected MAE per label (random classifier):')
    for label in labels:
        print(f'  Label {label}: MAE = {expected_mae[label]:.3f}, MSE = {expected_mse[label]:.3f}')
