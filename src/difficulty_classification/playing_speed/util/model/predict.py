import numpy as np

from src.difficulty_classification.playing_speed.util.features import extractor as feature_extractor_util


def get_predictions_from_X(X, pipeline, discrete=True, use_henle_rating=False):
    y_pred = pipeline.predict(X)

    if discrete:
        y_pred = np.round(y_pred).astype(int)  # round to nearest int value
        min_label, max_label = (1, 9) if use_henle_rating else (0, 2)
        y_pred = np.clip(y_pred, min_label, max_label)  # make sure we stay between 1 and 9
    return y_pred

def get_predictions_from_df(df, pipeline, discrete=True, use_henle_rating=False):
    feature_columns = df.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title',
         ]).dropna()
    feature_columns = ['left_100', 'left_75', 'left_95', 'left_avg', 'left_var', 'right_100', 'right_25', 'right_5', 'right_50', 'right_75', 'right_95', 'right_avg', 'right_var']

    X = df[feature_columns]
    return get_predictions_from_X(X, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_predictions_from_score_file(input_score_file_path, pipeline, discrete=True, use_henle_rating=False):
    features_df = feature_extractor_util.get_playing_speed_from_score_file(input_score_file_path)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_prediction_from_score_stream(stream, pipeline, discrete=True, use_henle_rating=False):
    features_df = feature_extractor_util.get_playing_speeds_from_score_stream(stream)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)
