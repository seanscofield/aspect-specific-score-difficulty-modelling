import random
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.difficulty_classification.playing_speed.util.data import loader as data_loader_util

### declare some vars
random_seed = 42  # hard-coded random state (for reproducibility)
np.random.seed(random_seed)
random.seed(random_seed)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
use_henle_rating = True
dataset = 'combined'
model_type = 'xgboost'  # must be 'random_forest' or 'xgboost'
n_trials = 100
min_features_to_select = 8

def load_json_ids(path):
    with open(path) as f:
        return set(json.load(f))

mkd_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_mkd.json")
cipi_ids_to_exclude = load_json_ids("../../../../resources/score_datasets/exclusions/exclude_cipi.json")
combined_ids_to_exclude = mkd_ids_to_exclude | cipi_ids_to_exclude

# load our feature data
feature_dataframe = data_loader_util.get_df(dataset=dataset)
feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]

# remove scores that are in our exclusion list
feature_dataframe = feature_dataframe[~feature_dataframe.index.astype(str).isin(combined_ids_to_exclude)]

feature_columns = feature_dataframe.columns.difference(
    ['mkd_rating', 'henle_rating', 'id', 'title']
).dropna()
X_full = feature_dataframe[feature_columns]

if use_henle_rating:
    y_full = feature_dataframe['henle_rating']
elif dataset == 'mkd':
    y_full = feature_dataframe['mkd_rating']
else:
    raise Exception('Invalid data set / rating combination!')

if dataset == 'mkd':
    dataset = 'mkd_9_class' if use_henle_rating else 'mkd_3_class'

# load test ids from split 0 to create train/test split
split_0_path = os.path.join(
    "../../../../resources", "score_datasets", "test_splits", dataset, "split_0.json"
)
with open(split_0_path) as f:
    test_ids = set(json.load(f))

# create training set (to be used in our bayesian optimization and RFECV) by excluding ids from our test set
train_mask = ~feature_dataframe.index.astype(str).isin(test_ids)
X = X_full.loc[train_mask]
y = y_full.loc[train_mask]

# keep track of the best selector & best score from our optuna trials
best_selector = None
best_score = 99999999

# declare objective function for optuna
def objective(trial):
    global best_selector, best_score

    if model_type == 'random_forest':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 30),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 4),
            'random_state': random_seed,
            'n_jobs': -1
        }
        model = RandomForestRegressor(**params)
    elif model_type == 'xgboost':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'random_state': random_seed,
            'n_jobs': -1
        }
        model = XGBRegressor(**params)
    else:
        raise ValueError('Unsupported model type! Should be \'random_forest\' or \'xgboost\'')

    selector = RFECV(estimator=model, step=1, cv=cv, scoring='neg_mean_absolute_error',
                     min_features_to_select=min_features_to_select,
                     n_jobs=-1)
    selector.fit(X, y)
    mean_cv_score = 0 - selector.cv_results_['mean_test_score'][selector.n_features_ - min_features_to_select]

    if mean_cv_score < best_score:
        best_selector = selector
        best_score = mean_cv_score

    return mean_cv_score


# run optimization and print res
sampler = optuna.samplers.TPESampler(seed=random_seed)
study = optuna.create_study(direction='minimize', sampler=sampler)
study.optimize(objective, n_trials=n_trials)

print('best hyperparameters:')
for k, v in study.best_params.items():
    print(f'{k}: {v}')
selected_features = X.columns[best_selector.support_]
print()
print('selected features:')
print(selected_features.tolist())

# plot model performance againt num selected features
scores = -best_selector.cv_results_['mean_test_score']

# The x-axis should start at 8 and have the same length as the scores array
n_features = np.arange(min_features_to_select, min_features_to_select + len(scores))
scores = -best_selector.cv_results_['mean_test_score']

plt.figure(figsize=(8, 5))
plt.plot(n_features, scores, marker='o')
plt.xlabel('Number of Features Selected')
plt.ylabel('MAE (CV)')
plt.title('Model Performance vs. Number of Features (Split 0 Train Set)')
plt.grid(True)
plt.tight_layout()
plt.show()
