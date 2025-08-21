import numpy as np
import random
import matplotlib.pyplot as plt
import optuna

from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import xgbordinal as xgbo

import data_loader_util

# --- SET GLOBAL RANDOM STATE ---
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# --- CONFIGURATION ---
use_henle_rating = True
dataset = 'combined'
model_type = 'xgboost_ordinal'  # or 'xgboost'
n_trials = 500

cv = KFold(n_splits=10, shuffle=True, random_state=SEED)

# --- LOAD DATA ---
feature_dataframe = data_loader_util.get_df(dataset=dataset)
feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]

feature_columns = feature_dataframe.columns.difference(
    ['mkd_rating', 'henle_rating', 'id', 'title',
     # 'left_chord_switch_ratio', 'right_chord_switch_ratio',
     # 'non_simultaneous_onset_ratio', 'alternation_ratio', 'hand_independence_index', 'accidental_ratio', 'flat_ratio',
     # 'abs_num_accidentals_in_signature', 'left_white_to_black_transition_ratio', 'num_accidentals_in_signature',
     # 'right_white_to_black_transition_ratio', 'sharp_ratio', 'num_accidentals_in_signature'
     'right_chord_5_ratio', 'left_chord_5_ratio', 'right_chord_5_time_ratio', 'left_chord_5_time_ratio',
     'hand_independence_index'
     ]
).dropna()
X = feature_dataframe[feature_columns]

if use_henle_rating:
    y = feature_dataframe['henle_rating'].values
elif dataset == 'mkd':
    y = feature_dataframe['mkd_rating'].values
else:
    raise Exception('Invalid label selection.')

# --- TRACK BEST RFECV SELECTOR ---
best_selector = None
best_score = float("inf")


# --- OBJECTIVE FUNCTION FOR OPTUNA ---
from sklearn.model_selection import cross_val_score

def objective(trial):
    if model_type == 'random_forest':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1500),
            'max_depth': trial.suggest_int('max_depth', 3, 30),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 4),
            'random_state': SEED,
            'n_jobs': -1
        }
        model = RandomForestRegressor(**params)

    elif model_type == 'xgboost':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1500),
            'max_depth': trial.suggest_int('max_depth', 3, 30),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'random_state': SEED,
            'n_jobs': -1
        }
        model = XGBRegressor(**params)

    elif model_type == 'xgboost_ordinal':
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1500),
            'max_depth': trial.suggest_int('max_depth', 3, 30),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'random_state': SEED,
            'n_jobs': -1
        }
        model = xgbo.XGBOrdinal(**params)

    else:
        raise ValueError("Unsupported model type.")

    # Evaluate using cross-validation (on full feature set)
    scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
    return -scores.mean()



# --- RUN OPTIMIZATION WITH FIXED SEED ---
sampler = optuna.samplers.TPESampler(seed=SEED)
study = optuna.create_study(direction='minimize', sampler=sampler)
study.optimize(objective, n_trials=n_trials)

# --- PRINT RESULTS ---
print("\n✅ Best hyperparameters:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")

selected_features = X.columns[best_selector.support_]
print("\n✅ Selected features:")
print(selected_features.tolist())

# --- PLOT PERFORMANCE CURVE ---
n_features = np.arange(1, len(best_selector.cv_results_["mean_test_score"]) + 1)
scores = -best_selector.cv_results_["mean_test_score"]

plt.figure(figsize=(8, 5))
plt.plot(n_features, scores, marker='o')
plt.xlabel("Number of Features Selected")
plt.ylabel("Mean Absolute Error (CV)")
plt.title("Model Performance vs. Number of Features")
plt.grid(True)
plt.tight_layout()
plt.show()
