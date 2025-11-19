from collections import defaultdict

from music21 import converter, chord, harmony
import pandas as pd

from src import util


def get_features_from_score_stream(score_stream):
    polyphony_data = {'right': {}, 'left': {}}
    hand_offsets = {'right': [], 'left': []}
    hand_notes_info = {'right': [], 'left': []}

    for part, hand in zip(score_stream.parts, ['right', 'left']):
        notes_and_chords = [n for n in part.flatten().notes if not isinstance(n, harmony.ChordSymbol)]

        chord_counts = defaultdict(int)
        total_notes = 0

        chord_time_by_size = defaultdict(float)
        total_time = 0.0
        for n in notes_and_chords:
            n_offset, n_duration = n.offset, n.quarterLength
            hand_offsets[hand].append(n_offset)
            hand_notes_info[hand].append((n_offset, n))

            if isinstance(n, chord.Chord):
                chord_size = len(n.pitches)
                chord_counts[chord_size] += 1
                chord_counts['chord_all'] += 1
                chord_time_by_size[chord_size] += n_duration
                chord_time_by_size['chord_all'] += n_duration

            total_notes += 1
            total_time += n_duration

        # calc chord ratios w/respect to time
        time_ratios = {
            f'chord_{s}_time_ratio': chord_time_by_size[s] / total_time for s in chord_time_by_size
        }

        try:
            time_ratios['chord_all_time_ratio'] = chord_time_by_size['chord_all'] / total_time
        except:
            time_ratios['chord_all_time_ratio'] = 0  # edge case for when a part has no notes/chords in it

        # calc chord ratios w/respect to total note+chord count
        count_ratios = {
            f'chord_{size}_ratio': chord_counts[size] / total_notes if total_notes > 0 else 0.0
            for size in chord_counts if isinstance(size, int)
        }
        count_ratios['chord_all_ratio'] = chord_counts['chord_all'] / total_notes if total_notes > 0 else 0.0

        # create combined dict of count & time ratios
        ratios = {**count_ratios, **time_ratios}
        polyphony_data[hand] = ratios

    data = dict(
        left_chord_2_ratio=polyphony_data['left'].get('chord_2_ratio', 0),
        left_chord_3_ratio=polyphony_data['left'].get('chord_3_ratio', 0),
        left_chord_4_ratio=polyphony_data['left'].get('chord_4_ratio', 0),
        left_chord_5_ratio=polyphony_data['left'].get('chord_5_ratio', 0),
        left_chord_all_ratio=polyphony_data['left'].get('chord_all_ratio', 0),
        right_chord_2_ratio=polyphony_data['right'].get('chord_2_ratio', 0),
        right_chord_3_ratio=polyphony_data['right'].get('chord_3_ratio', 0),
        right_chord_4_ratio=polyphony_data['right'].get('chord_4_ratio', 0),
        right_chord_5_ratio=polyphony_data['right'].get('chord_5_ratio', 0),
        right_chord_all_ratio=polyphony_data['right'].get('chord_all_ratio', 0),
        left_chord_2_time_ratio=polyphony_data['left'].get('chord_2_time_ratio', 0),
        left_chord_3_time_ratio=polyphony_data['left'].get('chord_3_time_ratio', 0),
        left_chord_4_time_ratio=polyphony_data['left'].get('chord_4_time_ratio', 0),
        left_chord_5_time_ratio=polyphony_data['left'].get('chord_5_time_ratio', 0),
        left_chord_all_time_ratio=polyphony_data['left'].get('chord_all_time_ratio', 0),
        right_chord_2_time_ratio=polyphony_data['right'].get('chord_2_time_ratio', 0),
        right_chord_3_time_ratio=polyphony_data['right'].get('chord_3_time_ratio', 0),
        right_chord_4_time_ratio=polyphony_data['right'].get('chord_4_time_ratio', 0),
        right_chord_5_time_ratio=polyphony_data['right'].get('chord_5_time_ratio', 0),
        right_chord_all_time_ratio=polyphony_data['right'].get('chord_all_time_ratio', 0),
    )

    return pd.DataFrame([data])


def get_features_from_score_file_path(input_score_file_path):
    score = converter.parse(input_score_file_path)
    score = util.convert_simultaneous_notes_to_chords(score)
    score = util.expand_with_fallback(score)
    return get_features_from_score_stream(score)
