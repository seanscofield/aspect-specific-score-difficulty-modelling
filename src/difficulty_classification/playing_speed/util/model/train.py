import os
from typing import Literal

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.difficulty_classification.playing_speed.util.model import io as model_io


# Specify the filename of the pickle file
model_dir = os.path.join(os.path.dirname(__file__), '../../resources/models/')

def train_model(X_train, y_train, model_type : Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LR',
                save_to_disk=True, overwrite=False):
    if model_type == 'LinReg':
        model = LinearRegression(fit_intercept=False)
    elif model_type == 'LogReg':
        model = LogisticRegression(solver='liblinear', random_state=42)
    elif model_type == 'RF':
        # 9-class combined
        model = RandomForestRegressor(
            n_estimators=237,
            max_depth=5,
            min_samples_split=4,
            min_samples_leaf=4,
            random_state=42
        )
    elif model_type == 'XGB':
        model = XGBRegressor(
            n_estimators=838,
            max_depth=16,
            learning_rate=0.010617047909311844,
            subsample=0.7387445929664572,
            colsample_bytree=0.535840283767677,
            random_state=42,
            objective='reg:squarederror'
        )
    else:
        raise Exception('`model_type` must be equal to "LinReg" or "LogReg" or "GB" or "RF"!')

    # Create pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    # Fit
    pipe.fit(X_train, y_train)

    if save_to_disk:
        pipeline_filepath = os.path.join(model_dir, 'pipeline.pkl')
        model_io.save_pipeline(pipe, filepath=pipeline_filepath, overwrite=overwrite)

    return pipe
