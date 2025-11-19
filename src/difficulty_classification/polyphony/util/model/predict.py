import numpy as np
import os

from src.difficulty_classification.polyphony.util.features import extractor as feature_extractor_util
from src.difficulty_classification.polyphony.util.model import io as model_io


def get_predictions_from_X(X, pipeline, discrete=True, use_henle_rating=False):
    y_pred = pipeline.predict(X)

    if discrete:
        y_pred = np.round(y_pred).astype(int)  # Round to nearest integer
        min_label, max_label = (1, 9) if use_henle_rating else (0, 2)
        y_pred = np.clip(y_pred, min_label, max_label)  # Ensure values stay within [1, 9]
    return y_pred

def get_predictions_from_df(df, pipeline, discrete=True, use_henle_rating=False):
    feature_columns = df.columns.difference(
        ['mkd_rating', 'henle_rating', 'id', 'title',
         ]).dropna()
    feature_columns = ['left_chord_2_ratio', 'left_chord_2_time_ratio', 'left_chord_3_ratio', 'left_chord_3_time_ratio',
                       'left_chord_4_ratio', 'left_chord_4_time_ratio', 'left_chord_5_ratio', 'left_chord_5_time_ratio',
                       'left_chord_all_ratio', 'left_chord_all_time_ratio', 'right_chord_2_ratio',
                       'right_chord_2_time_ratio', 'right_chord_3_time_ratio', 'right_chord_4_ratio',
                       'right_chord_4_time_ratio', 'right_chord_5_ratio', 'right_chord_5_time_ratio',
                       'right_chord_all_ratio', 'right_chord_all_time_ratio']
    X = df[feature_columns]
    return get_predictions_from_X(X, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_predictions_from_score_file(input_score_file_path, pipeline, discrete=True, use_henle_rating=False):
    features_df = feature_extractor_util.get_features_from_score_file_path(input_score_file_path)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)

def get_prediction_from_score_stream(stream, pipeline, discrete=True, use_henle_rating=False):
    features_df = feature_extractor_util.get_features_from_score_stream(stream)
    return get_predictions_from_df(features_df, pipeline, discrete=discrete, use_henle_rating=use_henle_rating)


if __name__ == '__main__':
    polyphony_model_dir = os.path.join(os.path.dirname(__file__),
                                       '../../resources/models/')
    pipeline_file_path = os.path.join(polyphony_model_dir, 'pipeline.pkl')

    pipeline = model_io.load_pipeline(filepath=pipeline_file_path)

    input_score_file_path = os.path.join(os.path.dirname(__file__),
                                         '../../../../difficulty_reduction/reduced_82.xml')
    print(get_predictions_from_score_file(input_score_file_path, pipeline, use_henle_rating=True, discrete=False))
