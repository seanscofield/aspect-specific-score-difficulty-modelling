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
    elif model_type == 'SVM':
        model = SVC(kernel='rbf', random_state=42)
    elif model_type == 'NN':
        model = MLPRegressor(hidden_layer_sizes=(100,),  # One hidden layer with 100 neurons
                             activation='relu',
                             solver='adam',
                             max_iter=5000,
                             random_state=42)
    elif model_type == 'LogReg':
        model = LogisticRegression(solver='liblinear', random_state=42)
    elif model_type == 'GB':
        model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    elif model_type == 'RF':
        # 3-class MKD
        # model = RandomForestRegressor(
        #     n_estimators=185,
        #     max_depth=26,
        #     min_samples_split=2,
        #     min_samples_leaf=1,
        #     random_state=42
        # )

        # 9-class combined
        model = RandomForestRegressor(
            n_estimators=194,
            max_depth=4,
            min_samples_split=6,
            min_samples_leaf=4,
            random_state=42
        )

        # 9-class mkd
        # model = RandomForestRegressor(
        #     n_estimators=368,
        #     max_depth=20,
        #     min_samples_split=7,
        #     min_samples_leaf=3,
        #     random_state=42
        # )

        # 9-class cipi
        # model = RandomForestRegressor(
        #     n_estimators=418,
        #     max_depth=4,
        #     min_samples_split=10,
        #     min_samples_leaf=1,
        #     random_state=42
        # )
    elif model_type == 'XGB':
        # Monotonic constraints: +1 means "predicted difficulty must not decrease as feature increases"
        # XGBoost wants a dict {feature_index: constraint}, not a list.
        # n_features = X_train.shape[1]
        # # +1 means "predicted difficulty must not decrease when this feature grows"
        # monotone_constraints = (0,)
        # for i in range(n_features - 1):
        #     monotone_constraints += (1,)

        # 3-class MKD
        # model = XGBRegressor(
        #     n_estimators=298,
        #     max_depth=13,
        #     learning_rate=0.24172121962051987,
        #     subsample=0.9202685958641561,
        #     colsample_bytree=0.5500587339988792,
        #     random_state=42,
        # )

        # 9-class combined
        model = XGBRegressor(
            n_estimators=309,
            max_depth=25,
            learning_rate=0.012127251577243802,
            subsample=0.930227595525003,
            colsample_bytree=0.5023518767995812,
            random_state=42,
        )

        # 9-class MKD
        # model = XGBRegressor(
        #     n_estimators=205,
        #     max_depth=21,
        #     learning_rate=0.2910882570941282,
        #     subsample=0.5054945946218856,
        #     colsample_bytree=0.675760829066606
        # )

        # 9-class CIPI
        # model = XGBRegressor(
        #     n_estimators=122,
        #     max_depth=3,
        #     learning_rate=0.025379426244474677,
        #     subsample=0.529200636398857,
        #     colsample_bytree=0.5853989566156966
        # )

    elif model_type == 'XGBClassifier':
        model = XGBClassifier(n_estimators=100,
                              learning_rate=0.1,
                              max_depth=3,
                              random_state=42,
                              objective='reg:squarederror')
    elif model_type == 'GAM':
        import scipy.sparse

        def to_array(self):
            return self.toarray()

        scipy.sparse.spmatrix.A = property(to_array)

        n_features = X_train.shape[1]
        terms = s(0, constraints='none')
        for i in range(n_features - 1):
            terms += s(i + 1, constraints='monotonic_inc')

        model = LinearGAM(terms)
    elif model_type == 'mord':
        model = mord.LogisticAT()
    else:
        raise Exception('`model_type` must be equal to "LinReg" or "LogReg" or "GB" or "RF"!')

    # Create pipeline
    pipe = Pipeline([
        ('scaler', MinMaxScaler()),
        ('model', model)
    ])

    # Fit
    pipe.fit(X_train, y_train)

    # # Get feature importance
    # importance = model.feature_importances_
    # feature_importance_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': importance})
    #
    # # Sort the DataFrame by importance
    # feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    #
    # # Plotting
    # plt.figure(figsize=(15, 6))
    # plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
    # plt.xlabel('Importance')
    # plt.title('Feature Importance')
    # plt.gca().invert_yaxis()  # Invert y-axis to have the most important feature on top
    # plt.show()

    if save_to_disk:
        pipeline_filepath = os.path.join(model_dir, 'pipeline.pkl')
        model_io.save_pipeline(pipe, filepath=pipeline_filepath, overwrite=overwrite)

    return pipe
