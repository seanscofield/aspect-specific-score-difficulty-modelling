import os
import random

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



df = pd.read_csv(
    os.path.join(os.path.dirname(__file__), 'qualifying_scores.csv'),
)

random_seed = 42  # for replicability
random.seed(random_seed)
new_df = df.sample(n=8, random_state=random_seed)

for idx, row in new_df.iterrows():
    input_score_file_path = os.path.join(os.path.dirname(__file__), row['path'])
    score = converter.parse(input_score_file_path)
    score = util.convert_simultaneous_notes_to_chords(score)
    score = util.expand_with_fallback(score)

    # get diff predictions
    fin_diff = get_fingering_prediction_from_model_with_stream(score, fingering_pipeline, discrete=True,
                                                               use_henle_rating=True)[0]
    ps_diff = get_playing_speed_prediction_from_model_with_stream(score, playing_speed_pipeline, discrete=True,
                                                                  use_henle_rating=True)[0]
    poly_diff = get_polyphony_prediction_from_model_with_stream(score, polyphony_pipeline, discrete=True,
                                                                use_henle_rating=True)[0]

    rand_fin = random.randint(1, 3)
    rand_ps = random.randint(1, 3)
    rand_poly = random.randint(1, 3)

    print(row['id'], row['title'], row['henle_rating'], row['path'], fin_diff - rand_fin, ps_diff - rand_ps,
          poly_diff - rand_poly)
