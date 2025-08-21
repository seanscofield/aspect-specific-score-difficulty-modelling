import os
from typing import Literal

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.linear_model import LinearRegression

from src.difficulty_classification.fingering.util.model import io as model_io

# Specify the filename of the pickle file
model_dir = os.path.join(os.path.dirname(__file__), '../../resources/models/')


def train_model(X_train, y_train,
                model_type: Literal['LinReg','LogReg','RF','XGB']='LinReg',
                save_to_disk=True, overwrite=False):
    """
    Train one of several regression models, including an XGBoost model
    with monotonic constraints on all features.
    """
    if model_type == 'LinReg':
        model = LinearRegression(fit_intercept=False)  # intercept in data via add_constant
    elif model_type == 'LogReg':
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(solver='liblinear', random_state=42)
    elif model_type == 'RF':
        # 9-class combined
        model = RandomForestRegressor(
            n_estimators=332,
            max_depth=26,
            min_samples_split=2,
            min_samples_leaf=4,
            random_state=42
        )
    elif model_type == 'XGB':
        # 9-class combined
        model = XGBRegressor(
            n_estimators=712,
            max_depth=3,
            learning_rate=0.010966039981402873,
            subsample=0.5814280176179019,
            colsample_bytree=0.9996250752914262,
            random_state=42
        )
    else:
        raise ValueError(f'Unknown model_type: {model_type}')

    # Create pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    # Fit to training data
    pipe.fit(X_train, y_train)

    # Save as pkl file to disk (so it can be used later on)
    if save_to_disk:
        pipeline_filepath = os.path.join(model_dir, f'pipeline.pkl')
        model_io.save_pipeline(
            pipe,
            filepath=pipeline_filepath,
            overwrite=overwrite
        )

    return pipe
