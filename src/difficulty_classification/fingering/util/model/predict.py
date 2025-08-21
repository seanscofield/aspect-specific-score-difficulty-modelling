import numpy as np

from src.difficulty_classification.fingering.util.features import extractor as feature_extractor_util


def get_predictions_from_X(X, pipeline, discrete=True, use_henle_rating=False):
    y_pred = pipeline.predict(X)

    if discrete:
        y_pred = np.round(y_pred).astype(int)  # Round to nearest integer
        min_label, max_label = (1, 9) if use_henle_rating else (0, 2)
        y_pred = np.clip(y_pred, min_label, max_label)  # Ensure values stay within [1, 9]
    return y_pred

def get_predictions_from_df(df, pipeline, discrete=True, use_henle_rating=False):
    feature_columns = df.columns.difference(['mkd_rating', 'henle_rating', 'id', 'title',
                                                            ]).dropna()
    feature_columns = ['left_100', 'left_50', 'left_75', 'left_avg', 'left_var', 'right_100', 'right_50', 'right_75', 'right_95', 'right_avg', 'right_var']
    X = df[feature_columns]
    return get_predictions_from_X(X, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_predictions_from_score_file(input_score_file_path, pipeline, discrete=True, use_henle_rating=False,
                                   already_has_fingering_annotations=False):
    features_df = feature_extractor_util.get_features_from_score_file_path(input_score_file_path,
                                                                           already_has_fingering_annotations=already_has_fingering_annotations)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_prediction_from_score_stream(stream, pipeline, discrete=True, use_henle_rating=False):
    features_df = feature_extractor_util.get_features_from_annotated_stream(stream)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)
