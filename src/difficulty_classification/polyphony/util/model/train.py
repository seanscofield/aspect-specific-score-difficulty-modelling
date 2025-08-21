import os
from typing import Literal
import mord

from pygam import LinearGAM, s
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBRegressor, XGBClassifier

from src.difficulty_classification.polyphony.util.model import io as model_io


# Specify the filename of the pickle file
model_dir = os.path.join(os.path.dirname(__file__), '../../resources/models/')


def train_model(X_train, y_train, model_type : Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LR',
                save_to_disk=True, overwrite=False):
    if model_type == 'LinReg':
        model = LinearRegression(fit_intercept=True)
    elif model_type == 'LogReg':
        model = LogisticRegression(solver='liblinear', random_state=42)
    elif model_type == 'RF':
        # 9-class combined
        model = RandomForestRegressor(
            n_estimators=108,
            max_depth=4,
            min_samples_split=7,
            min_samples_leaf=1,
            random_state=42
        )
    elif model_type == 'XGB':
        # 9-class combined
        model = XGBRegressor(
            n_estimators=227,
            max_depth=3,
            learning_rate=0.04441081109037705,
            subsample=0.5566120790603643,
            colsample_bytree=0.5945808110995313,
            random_state=42,
        )
    else:
        raise Exception('`model_type` must be equal to "LinReg" or "LogReg" or "GB" or "RF"!')

    # Create pipeline
    pipe = Pipeline([
        ('scaler', MinMaxScaler()),
        ('model', model)
    ])

    # Fit
    pipe.fit(X_train, y_train)

    if save_to_disk:
        pipeline_filepath = os.path.join(model_dir, 'pipeline.pkl')
        model_io.save_pipeline(pipe, filepath=pipeline_filepath, overwrite=overwrite)

    return pipe
