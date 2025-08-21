import numpy as np
import random
import matplotlib.pyplot as plt
import optuna

from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.difficulty_classification.playing_speed.util.data import loader as data_loader_util

### Declare some vars
random_seed = 42  # Hard-coded random state (for reproducibility)
np.random.seed(random_seed)
random.seed(random_seed)
cv = KFold(n_splits=5, shuffle=True, random_state=random_seed)
use_henle_rating = True
dataset = 'combined'
model_type = 'random_forest'  # must be 'random_forest' or 'xgboost'
n_trials = 50

# Load feature data
feature_dataframe = data_loader_util.get_df(dataset=dataset)
feature_dataframe = feature_dataframe.loc[:, feature_dataframe.nunique() > 1]
feature_columns = feature_dataframe.columns.difference(
    ['mkd_rating', 'henle_rating', 'id', 'title']
).dropna()
X = feature_dataframe[feature_columns]

if use_henle_rating:
    y = feature_dataframe['henle_rating'].values
elif dataset == 'mkd':
    y = feature_dataframe['mkd_rating'].values
else:
    raise Exception('Invalid data set / rating combination!')

# We'll keep track of the  best selector and score for our optuna trials
best_selector = None
best_score = 99999999

# Declare objective function for optuna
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
        raise ValueError('Unsupported model type! SHould be \'random_forest\' or \'xgboost\'')

    selector = RFECV(estimator=model, step=1, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
    selector.fit(X, y)
    mean_cv_score = 0 - selector.cv_results_['mean_test_score'][selector.n_features_ - 1]

    if mean_cv_score < best_score:
        best_selector = selector
        best_score = mean_cv_score

    return mean_cv_score


# Run optimization trials & print results
sampler = optuna.samplers.TPESampler(seed=random_seed)
study = optuna.create_study(direction='minimize', sampler=sampler)
study.optimize(objective, n_trials=n_trials)

print('Best hyper parameters:')
for k, v in study.best_params.items():
    print(f'{k}: {v}')
selected_features = X.columns[best_selector.support_]
print('\nSelected features:')
print(selected_features.tolist())

# Here, I also plot some helpful info
n_features = np.arange(1, len(best_selector.cv_results_['mean_test_score']) + 1)
scores = -best_selector.cv_results_['mean_test_score']

plt.figure(figsize=(8, 5))
plt.plot(n_features, scores, marker='o')
plt.xlabel('Number of Features Selected')
plt.ylabel('MAE (CV)')
plt.title('Model Perf vs. Number of Features')
plt.grid(True)
plt.tight_layout()
plt.show()
