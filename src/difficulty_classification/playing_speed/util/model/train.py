import os
from typing import Literal

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.difficulty_classification.playing_speed.util.model import io as model_io


# specify filename of pickle file
model_dir = os.path.join(os.path.dirname(__file__), '../../resources/models/')

def train_model(X_train, y_train, model_type : Literal['LinReg', 'LogReg', 'RF', 'GB'] = 'LR',
                save_to_disk=True, overwrite=False):
    if model_type == 'LinReg':
        model = LinearRegression(fit_intercept=False)
    elif model_type == 'LogReg':
        model = LogisticRegression(solver='liblinear', random_state=42)
    elif model_type == 'RF':
        # 3-class mkd
        model = RandomForestRegressor(
            n_estimators=799,
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42
        )

        # # 9-class mkd
        # model = RandomForestRegressor(
        #     n_estimators=177,
        #     max_depth=23,
        #     min_samples_split=2,
        #     min_samples_leaf=1,
        #     random_state=42
        # )
        #
        # # 9-class cipi
        # model = RandomForestRegressor(
        #     n_estimators=123,
        #     max_depth=12,
        #     min_samples_split=6,
        #     min_samples_leaf=2,
        #     random_state=42
        # )

        # 9-class combined
        # model = RandomForestRegressor(
        #     n_estimators=237,
        #     max_depth=5,
        #     min_samples_split=4,
        #     min_samples_leaf=4,
        #     random_state=42
        # )
    elif model_type == 'XGB':
        # 3-class mkd
        model = XGBRegressor(
            n_estimators=193,
            max_depth=17,
            learning_rate=0.12902243176584427,
            subsample=0.9983772188865779,
            colsample_bytree=0.9853130635811495,
            random_state=42
        )

        # 9-class mkd
        # model = XGBRegressor(
        #     n_estimators=799,
        #     max_depth=12,
        #     learning_rate=0.2899480043589821,
        #     subsample=0.731057379200564,
        #     colsample_bytree=0.6908716624483864,
        #     random_state=42
        # )
        #
        # # 9-class cipi
        # model = XGBRegressor(
        #     n_estimators=167,
        #     max_depth=3,
        #     learning_rate=0.01839222173969491,
        #     subsample=0.8455629680925733,
        #     colsample_bytree=0.5671593220859588,
        #     random_state=42
        # )

        # 9-class combined
        model = XGBRegressor(
            n_estimators=838,
            max_depth=16,
            learning_rate=0.010617047909311844,
            subsample=0.7387445929664572,
            colsample_bytree=0.535840283767677,
            random_state=42,
            # objective='reg:squarederror'
        )
    else:
        raise Exception('`model_type` must be equal to "LinReg" or "LogReg" or "GB" or "RF"!')

    # create pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    # fit
    pipe.fit(X_train, y_train)

    if save_to_disk:
        pipeline_filepath = os.path.join(model_dir, 'pipeline.pkl')
        model_io.save_pipeline(pipe, filepath=pipeline_filepath, overwrite=overwrite)

    return pipe
