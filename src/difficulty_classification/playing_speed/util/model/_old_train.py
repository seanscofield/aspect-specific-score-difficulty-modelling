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
        # 3-class MKD/RF
        # model = RandomForestRegressor(
        #     n_estimators=393,
        #     max_depth=15,
        #     min_samples_split=2,
        #     min_samples_leaf=1,
        #     random_state=42
        # )

        # 9-class combined/RF
        model = RandomForestRegressor(
            n_estimators=441,
            max_depth=30,
            min_samples_split=9,
            min_samples_leaf=1,
            random_state=42
        )

        # 9-class MKD/RF
        # model = RandomForestRegressor(
        #     n_estimators=759,
        #     max_depth=7,
        #     min_samples_split=2,
        #     min_samples_leaf=1,
        #     random_state=42
        # )

        # 9-class cipi/RF
        # model = RandomForestRegressor(
        #     n_estimators=113,
        #     max_depth=6,
        #     min_samples_split=9,
        #     min_samples_leaf=2,
        #     random_state=42
        # )

    elif model_type == 'XGB':
        # Monotonic constraints: +1 means "predicted difficulty must not decrease as feature increases"
        # XGBoost wants a dict {feature_index: constraint}, not a list.
        n_features = X_train.shape[1]
        # +1 means "predicted difficulty must not decrease when this feature grows"
        # monotone_constraints = (0, )
        # for i in range(n_features - 1):
        #     monotone_constraints += (1, )

        # model = XGBRegressor(
        #     n_estimators=200,
        #     learning_rate=0.1,
        #     max_depth=3,
        #     random_state=42,
        #     # monotone_constraints=monotone_constraints,
        #     objective='reg:squarederror'
        # )

        # 3-class MKD
        # model = XGBRegressor(
        #     n_estimators=439,
        #     max_depth=18,
        #     learning_rate=0.12213930427752288,
        #     subsample=0.5199650165737052,
        #     colsample_bytree=0.7689524490713613
        # )

        # 9-class combined
        model = XGBRegressor(
            n_estimators=361,
            max_depth=24,
            learning_rate=0.01006701374393278,
            subsample=0.7202432327296192,
            colsample_bytree=0.6615578522613895
        )

        # 9-class mkd
        # model = XGBRegressor(
        #     n_estimators=807,
        #     max_depth=8,
        #     learning_rate=0.15912798713994736,
        #     subsample=0.7962072844310213,
        #     colsample_bytree=0.5232252063599989,
        #     random_state=42
        # )

        # 9-class cipi
        # model = XGBRegressor(
        #     n_estimators=101,
        #     max_depth=5,
        #     learning_rate=0.029082129447037936,
        #     subsample=0.7623256054747697,
        #     colsample_bytree=0.6258731269092077,
        #     random_state=42
        # )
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
