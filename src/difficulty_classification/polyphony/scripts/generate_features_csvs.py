import json
import os

import pandas as pd

from src.difficulty_classification.polyphony.util.features import extractor as feature_extractor_util


mkd_henle_ratings_csv_file = '../resources/datasets/henle_ratings_mkd.csv'
mkd_music_xml_folder = '../../../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/'
mkd_features_output_file = '../resources/datasets/polyphony_features_mkd.csv'

cipi_music_xml_folder = '../../../../resources/score_datasets/CIPI/'
cipi_features_output_file = '../resources/datasets/polyphony_features_cipi.csv'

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
        input_score_file_path = os.path.join(os.path.dirname(__file__), mkd_music_xml_folder, f'{mkd_id}.xml')

        if os.path.exists(input_score_file_path):
            feature_df = feature_extractor_util.get_features_from_score_file(input_score_file_path)

            if feature_df is not None and not feature_df.empty:
                # Assume the returned feature_df has one row with all necessary columns
                row = feature_df.iloc[0].to_dict()
                row['id'] = mkd_id
                rows.append(row)

    # merge our features into df using `id` col
    features_df = pd.DataFrame(rows)
    df = df.merge(features_df, on='id', how='left')

    # set up final col order
    column_order = [
        'id', 'title',
        'left_chord_2_ratio',
        'left_chord_3_ratio',
        'left_chord_4_ratio',
        'left_chord_5_ratio',
        'left_chord_all_ratio',
        'right_chord_2_ratio',
        'right_chord_3_ratio',
        'right_chord_4_ratio',
        'right_chord_5_ratio',
        'right_chord_all_ratio',
        'left_chord_2_time_ratio',
        'right_chord_2_time_ratio',
        'left_chord_3_time_ratio',
        'right_chord_3_time_ratio',
        'left_chord_4_time_ratio',
        'right_chord_4_time_ratio',
        'left_chord_5_time_ratio',
        'right_chord_5_time_ratio',
        'left_chord_all_time_ratio',
        'right_chord_all_time_ratio',
        'mkd_rating', 'henle_rating'
    ]

    # reorder and export to csv
    df = df[column_order]
    df.to_csv(mkd_features_output_file, sep=';', index=False)
    print(f"Processed data saved to {mkd_features_output_file}")


def generate_features_file_cipi():
    with open(os.path.join(cipi_music_xml_folder, 'index.json')) as f:
        data = json.load(f)

    # sort by henle rating
    sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))

    # rows of feature data
    rows = []
    for cipi_id, item in sorted_data.items():
        file_path = os.path.join(cipi_music_xml_folder, 'scores', item['path']['1'])
        file_path = os.path.join(os.path.dirname(__file__), file_path)
        print(f'Processing {cipi_id} with file path {file_path}...')
        if os.path.exists(file_path):
            try:
                feature_df = feature_extractor_util.get_features_from_score_file_path(file_path)

                if feature_df is not None and not feature_df.empty:
                    row = feature_df.iloc[0].to_dict()
                    row['id'] = cipi_id
                    row['title'] = item.get('work_name', '')
                    row['henle_rating'] = item.get('henle', '')
                    rows.append(row)

            except Exception as e:
                print(f"Failed to process {cipi_id}: {e}")
                continue
        else:
            print("Uh oh, no such file!")

    # Make df
    df = pd.DataFrame(rows)

    # set final column order for our csv file
    column_order = [
        'id', 'title',
        'left_chord_2_ratio',
        'left_chord_3_ratio',
        'left_chord_4_ratio',
        'left_chord_5_ratio',
        'left_chord_all_ratio',
        'right_chord_2_ratio',
        'right_chord_3_ratio',
        'right_chord_4_ratio',
        'right_chord_5_ratio',
        'right_chord_all_ratio',
        'left_chord_2_time_ratio',
        'right_chord_2_time_ratio',
        'left_chord_3_time_ratio',
        'right_chord_3_time_ratio',
        'left_chord_4_time_ratio',
        'right_chord_4_time_ratio',
        'left_chord_5_time_ratio',
        'right_chord_5_time_ratio',
        'left_chord_all_time_ratio',
        'right_chord_all_time_ratio',
        'mkd_rating', 'henle_rating'
    ]

    # safely reorder columns (fill in missing ones with NaNs if nec.)
    for col in column_order:
        if col not in df.columns:
            df[col] = None
    df = df[column_order]

    df.to_csv(cipi_features_output_file, sep='~', index=False)
    print(f"Processed data saved to {cipi_features_output_file}")


if __name__ == '__main__':
    generate_features_file_mkd()
    generate_features_file_cipi()
