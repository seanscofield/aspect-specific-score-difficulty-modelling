import json
import os

from music21 import chord, converter, environment, note, stream
import pandas as pd

from src import util


from src.difficulty_classification.fingering.util.model.io import load_pipeline as load_fingering_pipeline
from src.difficulty_classification.fingering.util.model.predict import (
    get_prediction_from_score_stream as get_fingering_prediction_from_model_with_stream
)

from src.difficulty_classification.polyphony.util.model.io import load_pipeline as load_polyphony_pipeline
from src.difficulty_classification.polyphony.util.model.predict import (
    get_prediction_from_score_stream as get_polyphony_prediction_from_model_with_stream
)

from src.difficulty_classification.playing_speed.util.model.io import load_pipeline as load_playing_speed_pipeline
from src.difficulty_classification.playing_speed.util.model.predict import (
    get_prediction_from_score_stream as get_playing_speed_prediction_from_model_with_stream
)

fingering_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                            '../../src/difficulty_classification/fingering/resources/models/pipeline.pkl')
polyphony_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                            '../../src/difficulty_classification/polyphony/resources/models/pipeline.pkl')
playing_speed_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                                '../../src/difficulty_classification/playing_speed/resources/models/pipeline.pkl')

fingering_pipeline = load_fingering_pipeline(filepath=fingering_pipeline_file_path)
polyphony_pipeline = load_polyphony_pipeline(filepath=polyphony_pipeline_file_path)
playing_speed_pipeline = load_playing_speed_pipeline(filepath=playing_speed_pipeline_file_path)


# declare file paths
mkd_henle_ratings_csv_file = 'henle_ratings_mkd.csv'
mkd_music_xml_folder = 'Mikrokosmos-difficulty/musicxml/'

cipi_music_xml_folder = 'CIPI/'


with open(os.path.join('exclusions', 'exclude_cipi.json')) as f:
    cipi_exclude = json.load(f)

with open(os.path.join('exclusions', 'exclude_mkd.json')) as f:
    mkd_exclude = json.load(f)

combined_exclude = cipi_exclude + mkd_exclude

with open(os.path.join(cipi_music_xml_folder, 'index.json')) as f:
    data = json.load(f)



# sort CIPI data by henle rating (ascending)
sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))

cipi_items = []
for cipi_id, cipi_data in sorted_data.items():
    cipi_items.append([cipi_id, cipi_data['work_name'], cipi_data['henle'], f'../../src/difficulty_classification/fingering/resources/datasets/cipi_scores_with_finger_annot_d0_M/{cipi_id}.xml'])

# Create DataFrame
cipi_df = pd.DataFrame(cipi_items, columns=['id', 'title', 'henle_rating', 'path'])

mkd_df = pd.read_csv(
    mkd_henle_ratings_csv_file,
    sep=';',
    names=['id', 'title', 'henle_rating'],
    dtype={'id': str, 'title': str, 'henle_rating': int},
    skiprows=1
)
mkd_df['path'] = mkd_df['id'].apply(lambda x: f'../../src/difficulty_classification/fingering/resources/datasets/mkd_scores_with_finger_annot_d0_M/{x}.xml')

combined_df = pd.concat([mkd_df, cipi_df])
final_df = combined_df[~combined_df.id.isin(combined_exclude)]

qualifying_scores = []
for index, row in final_df.iterrows():
    qualifies = False

    if 5 <= row['henle_rating'] <= 7:
        input_score_file_path = os.path.join(os.path.dirname(__file__), row['path'])
        score = converter.parse(input_score_file_path)
        score = util.convert_simultaneous_notes_to_chords(score)

        num_measures = util.get_number_of_measures_from_stream(score)
        score = util.expand_with_fallback(score)

        if num_measures > 150:
            print(f'Score {row['id']} does not meet criteria! Too long!')
            continue

        # get diff predictions
        fin_diff = get_fingering_prediction_from_model_with_stream(score, fingering_pipeline, discrete=True,
                                                                   use_henle_rating=True)[0]
        ps_diff = get_playing_speed_prediction_from_model_with_stream(score, playing_speed_pipeline, discrete=True,
                                                                      use_henle_rating=True)[0]
        poly_diff = get_polyphony_prediction_from_model_with_stream(score, polyphony_pipeline, discrete=True,
                                                                    use_henle_rating=True)[0]

        # check if all diff values are >= 5
        if fin_diff >= 5 and ps_diff >= 5 and poly_diff >= 5:
            print(f'Score {row['id']} meets criteria!')
            qualifies = True

    # check if all diff values are >= 5
    if qualifies:
        print(f'Score {row['id']} meets criteria!')
        qualifying_scores.append(row)
    else:
        print(f'Score {row['id']} does not meet criteria!')


# create a new df from qualifying scores
new_df = pd.DataFrame(qualifying_scores)

# reset index of the new df
new_df.reset_index(drop=True, inplace=True)

new_df.to_csv('qualifying_scores_that_are_not_too_long.csv', index=False)

