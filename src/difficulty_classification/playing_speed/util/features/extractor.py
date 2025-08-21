from music21 import converter, harmony, tempo
import numpy as np
import pandas as pd

from src import util


def get_ioi_lists(score):
    # f[etch all of the tempos present in a score, as well as each of their offsets
    tempos = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
    tempo_info = sorted([(t.offset, t.number if t.number is not None else int(round(t.numberSounding)), t.referent) for t in tempos], key=lambda x: x[0])

    # My helper fn to fetch the tempo corresponding to any given note's offset in a score
    def get_current_tempo(offset):
        for i in range(len(tempo_info) - 1):
            if tempo_info[i][0] <= offset < tempo_info[i + 1][0]:
                return tempo_info[i]
        return tempo_info[-1]

    ioi_data = {'right': [], 'left': []}
    score_end_offset = score.highestTime  # this is the ending time of the score
    for part, hand in zip(score.parts, ['right', 'left']):
        notes = [element for element in part.flatten().notes if not isinstance(element, harmony.ChordSymbol)]
        if len(notes) == 0:
            # This shouldn't happen 99.9% of the time
            continue

        # Get IOIs
        for i in range(len(notes) - 1):
            cur_note_onset = notes[i].offset
            next_note_onset = notes[i+1].offset
            ioi_in_beats = next_note_onset - cur_note_onset

            current_tempo = get_current_tempo(cur_note_onset)
            bpm, beat_unit = current_tempo[1], current_tempo[2]
            beat_unit_in_quarters = beat_unit.quarterLength if beat_unit else 1.0
            seconds_per_quarter_note = 60 / bpm / beat_unit_in_quarters
            ioi_in_seconds = ioi_in_beats * seconds_per_quarter_note
            if ioi_in_seconds > 0:
                ioi_data[hand].append(ioi_in_seconds)

    return ioi_data['left'], ioi_data['right']

def get_playing_speeds_from_score_stream(score, hands=['right', 'left']):
    percentiles = [5, 25, 50, 75, 95, 100]
    ioi_list_left, ioi_list_right = get_ioi_lists(score)
    ioi_list_dict = {'left': ioi_list_left, 'right': ioi_list_right}

    speeds = {'left': {}, 'right': {}}
    for hand in hands:
        if len(ioi_list_dict[hand]) == 0:
            for percentile in percentiles:
                speeds[hand][percentile] = 0.0
            speeds[hand]['avg'] = 0.0
            speeds[hand]['var'] = 0.0  # Also include variance
        else:
            for percentile in percentiles:
                speed = 1 / np.percentile(ioi_list_dict[hand], 100 - percentile)
                speeds[hand][percentile] = speed
            avg_speed = np.mean([1/ioi for ioi in ioi_list_dict[hand]])
            variance = np.var([1 / ioi for ioi in ioi_list_dict[hand]])  # Also include variance
            speeds[hand]['avg'] = avg_speed
            speeds[hand]['var'] = variance

    data = dict(
                left_5=speeds['left'].get(5, 0),
                left_25=speeds['left'].get(25, 0),
                left_50=speeds['left'].get(50, 0),
                left_75=speeds['left'].get(75, 0),
                left_95=speeds['left'].get(95, 0),
                left_100=speeds['left'].get(100, 0),
                left_avg=speeds['left'].get('avg', 0),
                left_var=speeds['left'].get('var', 0),
                right_5=speeds['right'].get(5, 0),
                right_25=speeds['right'].get(25, 0),
                right_50=speeds['right'].get(50, 0),
                right_75=speeds['right'].get(75, 0),
                right_95=speeds['right'].get(95, 0),
                right_100=speeds['right'].get(100, 0),
                right_avg=speeds['right'].get('avg', 0),
                right_var=speeds['right'].get('var', 0),
                )

    return pd.DataFrame([data], columns=[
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
        'right_var'
    ])

def get_playing_speed_from_score_file(input_score_file_path):
    score = converter.parse(input_score_file_path)
    score = util.convert_simultaneous_notes_to_chords(score)
    score = util.expand_with_fallback(score)
    return get_playing_speeds_from_score_stream(score)
