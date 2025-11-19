from collections import defaultdict
import json
import os
from typing import Literal

import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor, XGBClassifier
import xgbordinal as xgbo

import data_loader_util


def load_json_ids(path):
    with open(path) as f:
        return set(json.load(f))

def accuracy_analysis(use_henle_rating=False, num_repeats=5,
                      dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd',
                      model_type: Literal['RF', 'XGB'] = 'RF'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)
    feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]  # drop constant columns

    mkd_ids_to_exclude = load_json_ids("../../resources/score_datasets/exclusions/exclude_mkd.json")
    cipi_ids_to_exclude = load_json_ids("../../resources/score_datasets/exclusions/exclude_cipi.json")
    combined_ids_to_exclude = mkd_ids_to_exclude | cipi_ids_to_exclude

    # remove scores that are in our exclusion list
    feature_dataframe = feature_dataframe[~feature_dataframe.index.astype(str).isin(combined_ids_to_exclude)]

    # set feature columns
    feature_columns = feature_dataframe.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title']
    ).dropna()

    # mkd 3-class rf
    feature_columns = ['left_100_fingering', 'left_100_speed', 'left_avg_fingering', 'left_chord_all_ratio', 'right_95_speed', 'right_chord_2_ratio', 'right_chord_all_ratio', 'right_var_speed']

    # # mkd 3-class xgb
    feature_columns = ['left_100_fingering', 'left_100_speed', 'left_25_speed', 'left_50_fingering', 'left_50_speed', 'left_5_speed', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_time_ratio', 'left_chord_all_ratio', 'left_var_fingering', 'left_var_speed', 'right_100_fingering', 'right_100_speed', 'right_25_speed', 'right_5_speed', 'right_75_fingering', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'right_var_speed']
    #
    # # mkd 9-class rf
    # feature_columns = ['left_100_fingering', 'left_100_speed', 'left_25_speed', 'left_50_speed', 'left_5_speed', 'left_95_fingering', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'left_var_speed', 'right_100_fingering', 'right_100_speed', 'right_50_fingering', 'right_50_speed', 'right_5_speed', 'right_75_fingering', 'right_75_speed', 'right_95_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_3_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'right_var_fingering', 'right_var_speed']
    #
    # # mkd 9-class xgb
    # feature_columns = ['left_100_fingering', 'left_100_speed', 'left_25_speed', 'left_50_speed', 'left_5_speed', 'left_75_fingering', 'left_95_fingering', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_3_ratio', 'left_chord_all_ratio', 'left_var_speed', 'right_100_fingering', 'right_100_speed', 'right_25_speed', 'right_50_fingering', 'right_50_speed', 'right_5_speed', 'right_75_fingering', 'right_95_fingering', 'right_95_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_all_time_ratio', 'right_var_fingering', 'right_var_speed']
    #
    # # cipi 9-class rf
    # feature_columns = ['accidental_ratio', 'left_100_fingering', 'left_100_speed', 'left_50_speed', 'left_75_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_4_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'left_var_fingering', 'right_100_fingering', 'right_100_speed', 'right_25_speed', 'right_50_speed', 'right_5_speed', 'right_75_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_4_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'sharp_ratio']
    #
    # # cipi 9-class xgb
    # feature_columns = ['accidental_ratio', 'flat_ratio', 'left_100_fingering', 'left_100_speed', 'left_25_fingering', 'left_25_speed', 'left_50_fingering', 'left_50_speed', 'left_5_fingering', 'left_5_speed', 'left_75_fingering', 'left_75_speed', 'left_95_fingering', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'left_var_fingering', 'left_var_speed', 'num_accidentals_in_signature', 'right_100_fingering', 'right_100_speed', 'right_25_fingering', 'right_25_speed', 'right_50_fingering', 'right_50_speed', 'right_5_speed', 'right_75_fingering', 'right_75_speed', 'right_95_fingering', 'right_95_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'right_var_fingering', 'right_var_speed', 'sharp_ratio']
    #
    # # combined 9-class rf
    # # feature_columns = ['accidental_ratio', 'flat_ratio', 'left_100_fingering', 'left_100_speed', 'left_25_fingering', 'left_25_speed', 'left_50_fingering', 'left_50_speed', 'left_5_fingering', 'left_5_speed', 'left_75_fingering', 'left_75_speed', 'left_95_fingering', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'left_var_fingering', 'left_var_speed', 'num_accidentals_in_signature', 'right_100_fingering', 'right_100_speed', 'right_25_fingering', 'right_25_speed', 'right_50_fingering', 'right_50_speed', 'right_5_fingering', 'right_5_speed', 'right_75_fingering', 'right_75_speed', 'right_95_fingering', 'right_95_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'right_var_fingering', 'right_var_speed', 'sharp_ratio']
    #
    # # combined 9-class xgb
    # # feature_columns = ['accidental_ratio', 'left_100_fingering', 'left_100_speed', 'left_25_speed', 'left_50_fingering', 'left_50_speed', 'left_5_speed', 'left_75_fingering', 'left_75_speed', 'left_95_fingering', 'left_95_speed', 'left_avg_fingering', 'left_avg_speed', 'left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio', 'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio', 'left_chord_all_ratio', 'left_chord_all_time_ratio', 'left_var_fingering', 'num_accidentals_in_signature', 'right_100_fingering', 'right_100_speed', 'right_25_fingering', 'right_25_speed', 'right_50_fingering', 'right_50_speed', 'right_5_speed', 'right_75_fingering', 'right_75_speed', 'right_95_fingering', 'right_95_speed', 'right_avg_fingering', 'right_avg_speed', 'right_chord_2_ratio', 'right_chord_2_time_ratio', 'right_chord_3_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio', 'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio', 'right_chord_all_ratio', 'right_chord_all_time_ratio', 'right_var_fingering', 'right_var_speed', 'sharp_ratio']

    # select proper labels
    if use_henle_rating:
        y = feature_dataframe['henle_rating']
    elif dataset == 'mkd':
        y = feature_dataframe['mkd_rating']
    else:
        raise Exception('Cannot have `use_henle_rating`=False and `dataset`!="mkd"')

    # Compute class weights inversely proportional to class frequencies
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight(class_weight='balanced', y=y)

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

    split_dir = os.path.join("../../resources", "score_datasets", "test_splits", split_folder)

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

        if model_type == 'RF':
            # mkd 3-class
            model = RandomForestRegressor(
                n_estimators=870,
                max_depth=7,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )

            # # mkd 9-class
            # model = RandomForestRegressor(
            #     n_estimators=590,
            #     max_depth=10,
            #     min_samples_split=2,
            #     min_samples_leaf=1,
            #     random_state=42
            # )
            #
            # # cipi 9-class
            # model = RandomForestRegressor(
            #     n_estimators=126,
            #     max_depth=19,
            #     min_samples_split=6,
            #     min_samples_leaf=2,
            #     random_state=42
            # )

            # combined 9-class
            # model = RandomForestRegressor(
            #     n_estimators=139,
            #     max_depth=12,
            #     min_samples_split=2,
            #     min_samples_leaf=1,
            #     random_state=42
            # )

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == 'XGB':
            # mkd 3-class
            model = XGBRegressor(
                n_estimators=114,
                max_depth=12,
                learning_rate=0.2955193058612555,
                subsample=0.9002681906249006,
                colsample_bytree=0.601136295770664,
                random_state=42,
            )

            # # mkd 9-class
            # model = XGBRegressor(
            #     n_estimators=701,
            #     max_depth=5,
            #     learning_rate=0.29968470348252874,
            #     subsample=0.8098704915577326,
            #     colsample_bytree=0.9126292392652401,
            #     random_state=42,
            # )

            # cipi 9-class
            # model = XGBRegressor(
            #     n_estimators=813,
            #     max_depth=4,
            #     learning_rate=0.035273531113813476,
            #     subsample=0.8145144327649994,
            #     colsample_bytree=0.5494567413680317,
            #     random_state=42,
            # )

            # combined 9-class
            # model = XGBRegressor(
            #     n_estimators=820,
            #     max_depth=6,
            #     learning_rate=0.052868022893751365,
            #     subsample=0.7847187050396487,
            #     colsample_bytree=0.8616416247501628,
            #     random_state=42,
            # )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        elif model_type == 'XGBClassifier':
            model = (XGBClassifier(
                # n_estimators=1000,
                #                   learning_rate=0.01,
                #                   max_depth=4,
                #                   random_state=42,
                #                   objective='reg:squarederror'
                                       )
                     .fit(X_train, y_train,
                                                                    # eval_set=[(X_test, y_test)]
                                                                    ))
            y_pred = model.predict(X_test)
        elif model_type == 'XGBo':
            # OLD
            model = xgbo.XGBOrdinal(
                n_estimators=1194,
                learning_rate=0.027568349363013944,
                max_depth=6,
                subsample=0.8112271899455037,
                colsample_bytree=0.6476577870085697,
                random_state=42,
            )

            # Recompute sample weights specifically for the training set
            from sklearn.utils.class_weight import compute_sample_weight
            train_sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

            model.fit(X_train, y_train, sample_weight=train_sample_weights)
            y_pred = model.predict(X_test)
            pass
        else:
            raise Exception('`model_type` must be "LR", "GB", or "RF"!')

        # convert floating-point predictions to integers in range 1-9
        y_pred = np.round(y_pred).astype(int)  # Round to nearest integer

        if use_henle_rating:
            y_pred = np.clip(y_pred, 1, 9)  # ensure values stay within [1, 9]
        else:
            y_pred = np.clip(y_pred, 0, 2)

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
