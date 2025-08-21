import os

import numpy as np
import pandas as pd

from src import util
from src.difficulty_classification.fingering.util.features import stats as fingering_stats_util


def get_features_from_annotated_stream(stream):
    note_finger_pairs = fingering_stats_util.get_note_finger_pairs_from_stream(stream)

    costs_left = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "left")
    costs_right = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "right")

    try:
        percentiles_left = np.percentile(costs_left, [0, 5, 25, 50, 75, 95, 100])
        avg_left = np.mean(costs_left)
    except:
        percentiles_left = [0.0] * 7
        avg_left = 0.0
    try:
        percentiles_right = np.percentile(costs_right, [0, 5, 25, 50, 75, 95, 100])
        avg_right = np.mean(costs_right)
    except:
        percentiles_right = [0.0] * 7
        avg_right = 0.0

    data = dict(left_0=percentiles_left[0],
                left_5=percentiles_left[1],
                left_25=percentiles_left[2],
                left_50=percentiles_left[3],
                left_75=percentiles_left[4],
                left_95=percentiles_left[5],
                left_100=percentiles_left[6],
                left_avg=avg_left,
                right_0=percentiles_right[0],
                right_5=percentiles_right[1],
                right_25=percentiles_right[2],
                right_50=percentiles_right[3],
                right_75=percentiles_right[4],
                right_95=percentiles_right[5],
                right_100=percentiles_right[6],
                right_avg=avg_right,
                left_var=np.var(costs_left),
                right_var=np.var(costs_right))

    return pd.DataFrame([data], columns=[
                       'left_0', 'left_5', 'left_25', 'left_50', 'left_75', 'left_95', 'left_100', 'left_avg',
                       'right_0', 'right_5', 'right_25', 'right_50', 'right_75', 'right_95', 'right_100', 'right_avg',
                       'left_var', 'right_var'])


def get_features_from_annotated_score_file_path(input_score_file_path):
    note_finger_pairs = fingering_stats_util.get_note_finger_pairs(input_score_file_path)

    costs_left = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "left")
    costs_right = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "right")

    try:
        percentiles_left = np.percentile(costs_left, [0, 5, 25, 50, 75, 95, 100])
        avg_left = np.mean(costs_left)
    except:
        percentiles_left = [0.0] * 7
        avg_left = 0.0

    try:
        percentiles_right = np.percentile(costs_right, [0, 5, 25, 50, 75, 95, 100])
        avg_right = np.mean(costs_right)
    except:
        percentiles_right = [0.0] * 7
        avg_right = 0.0

    data = dict(left_0=percentiles_left[0],
                left_5=percentiles_left[1],
                left_25=percentiles_left[2],
                left_50=percentiles_left[3],
                left_75=percentiles_left[4],
                left_95=percentiles_left[5],
                left_100=percentiles_left[6],
                left_avg=avg_left,
                right_0=percentiles_right[0],
                right_5=percentiles_right[1],
                right_25=percentiles_right[2],
                right_50=percentiles_right[3],
                right_75=percentiles_right[4],
                right_95=percentiles_right[5],
                right_100=percentiles_right[6],
                right_avg=avg_right,
                left_var=np.var(costs_left),
                right_var=np.var(costs_right))

    return pd.DataFrame([data], columns=[
                       'left_0', 'left_5', 'left_25', 'left_50', 'left_75', 'left_95', 'left_100', 'left_avg',
                       'right_0', 'right_5', 'right_25', 'right_50', 'right_75', 'right_95', 'right_100', 'right_avg',
                       'left_var', 'right_var'])


def get_features_from_score_file_path(input_score_file_path, already_has_fingering_annotations=False):
    if already_has_fingering_annotations:
        return get_features_from_annotated_score_file_path(input_score_file_path)
    else:
        annotated_score_file_path = os.path.join(os.path.dirname(__file__),
                                                 f'tmp_annotated_{os.path.basename(input_score_file_path)}.xml')
        util.generate_updated_score_with_fingerings(input_score_file_path, annotated_score_file_path)
        try:
            return get_features_from_annotated_score_file_path(annotated_score_file_path)
        finally:
            os.remove(annotated_score_file_path)
