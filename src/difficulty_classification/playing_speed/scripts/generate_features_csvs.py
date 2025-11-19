import json
import os

import pandas as pd

from src.difficulty_classification.playing_speed.util.features import extractor as feature_extractor_util


# declare file paths
mkd_henle_ratings_csv_file = '../resources/datasets/henle_ratings_mkd.csv'
mkd_music_xml_folder = '../../../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/'
mkd_features_output_file = '../resources/datasets/playing_speed_features_mkd.csv'

cipi_music_xml_folder = '../../../../resources/score_datasets/CIPI/'
cipi_features_output_file = '../resources/datasets/playing_speed_features_cipi.csv'

def generate_features_file_mkd():
    df = pd.read_csv(
        mkd_henle_ratings_csv_file,
        sep=';',
        names=['id', 'title', 'henle_rating'],
        dtype={'id': int, 'title': str, 'henle_rating': int},
        skiprows=1
    )

    def assign_mkd_rating(identifier):
        if 1 <= identifier < 67:
            return 0
        elif 67 <= identifier < 122:
            return 1
        else:
            return 2

    df['mkd_rating'] = df['id'].apply(assign_mkd_rating)

    train_ids = list(range(1, 154))

    # Here, we create an empty list to store the feature data for each MKD score
    rows = []
    for mkd_id in train_ids:
        print(f'Processing {mkd_id}...')
        input_score_file_path = os.path.join(
            os.path.dirname(__file__),
            mkd_music_xml_folder,
            f'{mkd_id}.xml'
        )

        if os.path.exists(input_score_file_path):
            feature_df = feature_extractor_util.get_features_from_score_file_path(input_score_file_path)
            row = feature_df.iloc[0].to_dict()
            row['id'] = mkd_id
            rows.append(row)

    # Merge features into the main dataframe using `id` column
    features_df = pd.DataFrame(rows)
    df = df.merge(features_df, on='id', how='left')

    # Here, we declare an explicit column order to use in our output csv file
    column_order = [
        'id', 'title',
        'left_5',
        'left_25',
        'left_50',
        'left_75',
        'left_95',
        'left_100',
        'left_avg',
        'left_var',
        'right_5',
        'right_25',
        'right_50',
        'right_75',
        'right_95',
        'right_100',
        'right_avg',
        'right_var',
        'mkd_rating', 'henle_rating'
    ]

    # reorder columns & export to a csv file
    df = df[column_order]
    df.to_csv(mkd_features_output_file, sep=';', index=False)
    print(f"MKD feature data saved to {mkd_features_output_file}")


def generate_features_file_cipi():
    with open(os.path.join(cipi_music_xml_folder, 'index.json')) as f:
        data = json.load(f)

    # sort CIPI data by henle rating (ascending)
    sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))

    # empty list to store feature data for each cipi score
    rows = []
    for cipi_id, item in sorted_data.items():
        file_path = os.path.join(cipi_music_xml_folder, 'scores', item['path']['1'])
        file_path = os.path.join(os.path.dirname(__file__), file_path)
        print(f'Processing {cipi_id} at file path {file_path}...')
        if os.path.exists(file_path):
            try:
                # Get precomputed features from extractor
                feature_df = feature_extractor_util.get_features_from_score_file_path(file_path)
                row = feature_df.iloc[0].to_dict()
                row['id'] = cipi_id
                row['title'] = item['work_name']
                row['henle_rating'] = item['henle']
                rows.append(row)
            except Exception as e:
                print(f"Failed to process {cipi_id}: {e}")
                if 'list index' not in str(e):
                    raise
                continue

    # make df from rows
    df = pd.DataFrame(rows)

    # Here, we declare an explicit column order to use in our output csv file
    column_order = [
        'id', 'title',
        'left_5',
        'left_25',
        'left_50',
        'left_75',
        'left_95',
        'left_100',
        'left_avg',
        'left_var',
        'right_5',
        'right_25',
        'right_50',
        'right_75',
        'right_95',
        'right_100',
        'right_avg',
        'right_var',
        'henle_rating'
    ]

    # reorder columns safely (and replace any missing data w/NaN)
    for col in column_order:
        if col not in df.columns:
            df[col] = None
    df = df[column_order]

    df.to_csv(cipi_features_output_file, sep='~', index=False)
    print(f"Feature data saved to {cipi_features_output_file}")


if __name__ == '__main__':
    generate_features_file_mkd()
    # generate_features_file_cipi()
