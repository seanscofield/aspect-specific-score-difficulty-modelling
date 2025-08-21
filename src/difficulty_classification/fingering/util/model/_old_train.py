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
        # 3-class MKD/RF with transition ratio features
        # model = RandomForestRegressor(
        #     n_estimators=190,
        #     max_depth=15,
        #     min_samples_split=7,
        #     min_samples_leaf=1,
        #     random_state=42
        # )

        # 3-class MKD/RF
        # model = RandomForestRegressor(
        #     n_estimators=348,
        #     max_depth=20,
        #     min_samples_split=10,
        #     min_samples_leaf=1,
        #     random_state=42
        # )

        # 9-class combined/RF
        model = RandomForestRegressor(
            n_estimators=270,
            max_depth=13,
            min_samples_split=6,
            min_samples_leaf=1,
            random_state=42
        )

        # 9-class CIPI/RF
        # model = RandomForestRegressor(
        #     n_estimators=917,
        #     max_depth=7,
        #     min_samples_split=4,
        #     min_samples_leaf=1,
        #     random_state=42,
        # )

        # 9-class MKD/RF
        # model = RandomForestRegressor(
        #     n_estimators=879,
        #     max_depth=28,
        #     min_samples_split=10,
        #     min_samples_leaf=4,
        #     random_state=42,
        # )
    elif model_type == 'XGB':
        # # Monotonic constraints: +1 means "predicted difficulty must not decrease as feature increases"
        # # XGBoost wants a dict {feature_index: constraint}, not a list.
        # n_features = X_train.shape[1]
        # # +1 means "predicted difficulty must not decrease when this feature grows"
        # monotone_constraints = (0, )
        # for i in range(n_features - 1):
        #     monotone_constraints += (1, )

        # 3-class MKD/XGB
        # model = XGBRegressor(
        #     n_estimators=401,
        #     max_depth=12,
        #     learning_rate=0.11979073029296078,
        #     subsample=0.9974848872582102,
        #     colsample_bytree=0.7919334202607545,
        #     random_state=42
        # )

        # 9-class combined/XGB
        model = XGBRegressor(
            n_estimators=469,
            max_depth=3,
            learning_rate=0.019155852323132647,
            subsample=0.5862148576157105,
            colsample_bytree=0.6095155873851478,
            random_state=42
        )

        # 9-class cipi/XGB
        # model = XGBRegressor(
        #     n_estimators=142,
        #     max_depth=3,
        #     learning_rate=0.0727929274106416,
        #     subsample=0.7687533475952425,
        #     colsample_bytree=0.5541621465420762,
        #     random_state=42
        # )

        # 9-class mkd/XGB
        # model = XGBRegressor(
        #     n_estimators=295,
        #     max_depth=14,
        #     learning_rate=0.011020122366651688,
        #     subsample=0.6267165944463178,
        #     colsample_bytree=0.5733418718776098,
        #     random_state=42,
        # )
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
