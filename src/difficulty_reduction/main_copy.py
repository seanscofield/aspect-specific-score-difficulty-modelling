from collections import OrderedDict
import copy
import os
import random
from typing import Literal

from music21 import chord, converter, environment, note, stream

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

from src.difficulty_classification.fingering.util.features import stats as fingering_stats_util
from src.difficulty_classification.fingering.util.features import extractor as fingering_feature_extractor
from src.difficulty_classification.polyphony.util.features import extractor as poly_feature_extractor

from src import util

# Set the correct path to MuseScore
environment.set('musicxmlPath', '/Applications/MuseScore 4.app/Contents/MacOS/mscore')

def least_important_note(notes):
    note_durations = {}
    note_beat_strengths = {}
    for note in notes:
        note_durations[note] = note.quarterLength
        note_beat_strengths[note] = note.beatStrength

    min_value = min(note_durations.values())
    candidates = [
        item for item, decrease in note_durations.items()
        if decrease == min_value
    ]

    if len(candidates) > 0:
        min_value = min(note_beat_strengths.values())
        candidates = [
            item for item, decrease in note_beat_strengths.items()
            if decrease == min_value
        ]

    return random.choice(candidates)


def find_most_difficult_ps_notes(original_score, start_measure, num_measures):
    start_measure_padded = max(1, start_measure - 1)

    chunk_stream = util.get_measures_from_stream(original_score, start_measure, num_measures)
    chunk_stream_padded = util.get_measures_from_stream(original_score, start_measure_padded,
                                                        num_measures + (start_measure - start_measure_padded))

    ioi_mapping = util.get_note_ioi_mappings_by_part(chunk_stream_padded)

    max_ps_notes = {'right': {}, 'left': {}}

    for i, part in enumerate(chunk_stream.parts):
        elements = set(part.flatten().notes)
        try:
            ioi_mapping[i] = dict((k, v) for k, v in ioi_mapping[i].items() if v > 0.0 and k in elements)
        except:
            pass

    for i, hand in zip([0, 1], ['right', 'left']):
        if len(ioi_mapping[i]) > 0:
            min_value = min(ioi_mapping[i].values())
            candidates = [
                item for item, decrease in ioi_mapping[i].items()
                if decrease == min_value
            ]

            if len(candidates) > 0:
                most_difficult_note = least_important_note(candidates)
            else:
                most_difficult_note = candidates[0]

            max_ps_notes[hand]['note'] = most_difficult_note
            max_ps_notes[hand]['value'] = 1 / min_value
            rest_duration = most_difficult_note.duration.type
            rest_replacement_element = note.Rest(duration=note.Duration(rest_duration))
            max_ps_notes[hand]['replacement'] = rest_replacement_element

    return max_ps_notes


def find_most_difficult_fingering_notes(original_score, start_measure, num_measures, update_fingering_annotations=False):
    start_measure_for_fingering = max(1, start_measure - 3)
    num_measures_for_fingering = (start_measure - start_measure_for_fingering) + num_measures + 3

    start_measure_padded = max(1, start_measure_for_fingering - 3)
    chunk_stream = util.get_measures_from_stream(original_score, start_measure, num_measures)
    chunk_stream_padded = util.get_measures_from_stream(original_score, start_measure_padded,
                                                        num_measures_for_fingering + (start_measure_for_fingering - start_measure_padded) + 3)

    note_finger_pairs = fingering_stats_util.get_note_finger_pairs_from_stream(chunk_stream_padded)
    costs_left = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "left")
    costs_right = fingering_stats_util.get_finger_transition_costs(note_finger_pairs, "right")

    original_chunk_stream_padded = copy.deepcopy(chunk_stream_padded)

    print(f'Num measures: {num_measures}')
    max_fin_notes = {'right': {}, 'left': {}}
    for i, (part, pad_part) in enumerate(zip(chunk_stream.parts, chunk_stream_padded.parts)):
        hand = 'right' if i == 0 else 'left'
        note_removal_values = {}
        for measure in part.getElementsByClass(stream.Measure):
            measure_number = measure.number
            print(f'measure number: {measure_number}')
            for element in measure.notes:
                if isinstance(element, note.Note):
                    # temporarily replace note with rest note
                    rest_duration = element.duration.type
                    rest_replacement_element = note.Rest(duration=note.Duration(rest_duration))
                    pad_part.replace(element, rest_replacement_element, recurse=True)

                    if update_fingering_annotations:
                        util.update_fingerings_for_score(chunk_stream_padded,
                                                         start_measure=start_measure_for_fingering - start_measure_padded + 1 + measure_number - 1,
                                                         num_measures=7,
                                                         update_left=hand == 'left',
                                                         update_right=hand == 'right'
                                                         )

                    cur_note_finger_pairs = fingering_stats_util.get_note_finger_pairs_from_stream(chunk_stream_padded)
                    cur_costs = fingering_stats_util.get_finger_transition_costs(cur_note_finger_pairs, hand)
                    if hand == 'right':
                        note_removal_values[element] = (sum(costs_right) - sum(cur_costs), rest_replacement_element)
                    else:
                        note_removal_values[element] = (sum(costs_left) - sum(cur_costs), rest_replacement_element)

                    # Add note back to its original place
                    pad_part.replace(rest_replacement_element, element, recurse=True)
                else:
                    pitches = sorted(element.pitches, key=lambda p: p.midi)  # from low to high
                    best_value = -99999
                    best_replacement_element = None

                    pitches_to_try = pitches[1:]
                    for pitch_to_remove in pitches_to_try:
                        # create new chord w/the remaining pitches
                        remaining_pitches = [p for p in pitches if p != pitch_to_remove]
                        if len(remaining_pitches) == 1:
                            replacement_element = note.Note(remaining_pitches[0])
                        else:
                            replacement_element = chord.Chord(remaining_pitches)

                        # copy metadata
                        replacement_element.duration = element.duration
                        replacement_element.offset = element.offset
                        pad_part.replace(element, replacement_element, recurse=True)

                        if update_fingering_annotations:
                            util.update_fingerings_for_score(chunk_stream_padded,
                                                             start_measure=start_measure_for_fingering - start_measure_padded + 1 + measure_number - 1,
                                                             num_measures=7,
                                                             update_left=hand == 'left',
                                                             update_right=hand == 'right'
                                                             )

                        cur_note_finger_pairs = fingering_stats_util.get_note_finger_pairs_from_stream(chunk_stream_padded)
                        cur_costs = fingering_stats_util.get_finger_transition_costs(cur_note_finger_pairs, hand)
                        if hand == 'right':
                            value = sum(costs_right) - sum(cur_costs)
                        else:
                            value = sum(costs_left) - sum(cur_costs)

                        if value > best_value:
                            best_value = value
                            best_replacement_element = replacement_element

                        pad_part.replace(replacement_element, element, recurse=True)

                    note_removal_values[element] = (best_value, best_replacement_element)

            util.copy_fingering_annotations(original_chunk_stream_padded, chunk_stream_padded)

        max_value = max(map(lambda val: val[0], note_removal_values.values()))
        candidates = [
            item for item, (decrease, repl_element) in note_removal_values.items()
            if decrease == max_value
        ]

        if len(candidates) > 0:
            most_difficult_note = least_important_note(candidates)
        else:
            most_difficult_note = candidates[0]

        max_fin_notes[hand]['note'] = most_difficult_note
        max_fin_notes[hand]['value'] = max_value
        max_fin_notes[hand]['replacement'] = note_removal_values[most_difficult_note][1]

    return max_fin_notes


def find_most_difficult_poly_chords(original_score, start_measure, num_measures):
    chunk_stream = util.get_measures_from_stream(original_score, start_measure, num_measures)
    max_poly_notes = {'right': {}, 'left': {}}
    for i, part in enumerate(chunk_stream.parts):
        hand = 'right' if i == 0 else 'left'
        chord_pitch_counts = {element: len(element.pitches) for element in part.flatten().notes if isinstance(element, chord.Chord)}
        if len(chord_pitch_counts) > 0:
            max_value = max(chord_pitch_counts.values())
            candidates = [
                item for item, decrease in chord_pitch_counts.items()
                if decrease == max_value
            ]

            if len(candidates) > 0:
                chosen_chord = least_important_note(candidates)
            else:
                chosen_chord = candidates[0]

            lowest_pitch = min(chosen_chord.pitches)
            replacement_element = note.Note(lowest_pitch)
            replacement_element.duration = chosen_chord.duration
            replacement_element.offset = chosen_chord.offset

            max_poly_notes[hand]['note'] = chosen_chord
            max_poly_notes[hand]['value'] = 1
            max_poly_notes[hand]['replacement'] = replacement_element
        else:
            max_poly_notes[hand]['note'] = None
            max_poly_notes[hand]['value'] = 0
            max_poly_notes[hand]['replacement'] = None

    return max_poly_notes

def simplify_chord_by_pitch(chord_to_simplify):
    """
    Simplifies a chord by removing one note using a simple, pitch-based strategy.

    1. If a note name is doubled, it removes the highest instance of that note.
    2. Otherwise, it removes the single highest note of the chord.
    """
    # We need at least 2 notes to safely simplify without creating a single note
    if not chord_to_simplify.isChord:
        return chord_to_simplify

    pitches = sorted(chord_to_simplify.pitches, key=lambda p: p.midi)  # from low to high

    # Note: The below cases shouldn't really happen, but I've seen at least one instance occur. So I simply replace any
    # 1-pitch chords with normal 1-pitch notes, and any empty chords with rest notes
    if len(pitches) == 0:
        rest_duration = chord_to_simplify.duration.type
        rest_replacement_element = note.Rest(duration=note.Duration(rest_duration))
        return rest_replacement_element
    if len(pitches) == 1:
        replacement_element = note.Note(pitches[0])
        replacement_element.duration = chord_to_simplify.duration
        replacement_element.offset = chord_to_simplify.offset
        return replacement_element

    # count instances of each pitch name
    pitch_name_counts = {}
    for p in pitches:
        if p.name not in pitch_name_counts:
            pitch_name_counts[p.name] = 1
        else:
            pitch_name_counts[p.name] += 1

    # find 1st dupl pitch
    dupl_note_name = None
    for p in pitches[::-1]:  # try to find highest duplicated pitch, if one exists
        if pitch_name_counts[p.name] > 1:
            dupl_note_name = p.name
            break

    # dupl_note_name = next((name for name, count in pitch_name_counts.items() if count > 1), None)

    if dupl_note_name:
        # case 1: remove highest pitch of dupl note (e.g., if 2 C notes, remove highest one)
        pitches_to_check = [p for p in chord_to_simplify.pitches if p.name == dupl_note_name]
        pitch_to_remove = max(pitches_to_check, key=lambda p: p.midi)
    else:
        # case 2: no duplicate notes, so we just remove highest note of tjhe chord
        pitch_to_remove = pitches[-1]

    remaining_pitches = [p for p in pitches if p != pitch_to_remove]
    if len(remaining_pitches) == 1:
        replacement_element = note.Note(remaining_pitches[0])
    else:
        replacement_element = chord.Chord(remaining_pitches)

    # copy metadata from orig chord.
    replacement_element.duration = chord_to_simplify.duration
    replacement_element.offset = chord_to_simplify.offset

    return replacement_element

def find_most_difficult_poly_chords_v2(original_score, start_measure, num_measures):
    chunk_stream = util.get_measures_from_stream(original_score, start_measure, num_measures)
    max_poly_notes = {'right': {}, 'left': {}}
    for i, part in enumerate(chunk_stream.parts):
        hand = 'right' if i == 0 else 'left'
        chord_pitch_counts = {element: len(element.pitches) for element in part.flatten().notes if isinstance(element, chord.Chord)}
        if len(chord_pitch_counts) > 0:
            max_value = max(chord_pitch_counts.values())
            candidates = [
                item for item, decrease in chord_pitch_counts.items()
                if decrease == max_value
            ]

            if len(candidates) > 0:
                chosen_chord = least_important_note(candidates)
            else:
                chosen_chord = candidates[0]

            replacement_element = simplify_chord_by_pitch(chosen_chord)

            max_poly_notes[hand]['note'] = chosen_chord
            max_poly_notes[hand]['value'] = 1
            max_poly_notes[hand]['replacement'] = replacement_element
        else:
            max_poly_notes[hand]['note'] = None
            max_poly_notes[hand]['value'] = 0
            max_poly_notes[hand]['replacement'] = None

    return max_poly_notes


def reduce_score_difficulty(input_score_file_path, output_score_file_path,
                            desired_fingering_henle_rating: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9],
                            desired_playing_speed_henle_rating: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9],
                            desired_polyphony_henle_rating: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9],
                            fingering_pipeline,
                            playing_speed_pipeline,
                            polyphony_pipeline,
                            window_size_in_measures=4,
                            max_iterations_without_an_update = 50,
                            c = 1,
                            d = 1,
                            already_has_fingering_annotations=False,
                            random_seed=None):

    # optional (allows for reproducible runs)
    if random_seed is not None:
        random.seed(random_seed)

    score = converter.parse(input_score_file_path)
    score = util.convert_simultaneous_notes_to_chords(score)
    # score = score.expandRepeats()  # Don't use this for reduction
    if already_has_fingering_annotations is False:
        score = util.update_fingerings_for_score(score)

    cur_fin_diff = get_fingering_prediction_from_model_with_stream(score, fingering_pipeline,
                                                                   discrete=False)[0]

    cur_ps_diff = get_playing_speed_prediction_from_model_with_stream(score, playing_speed_pipeline, discrete=False)[0]
    cur_poly_diff = get_polyphony_prediction_from_model_with_stream(score, polyphony_pipeline,
                                                                    discrete=False)[0]

    print(f'Original fingering difficulty: {cur_fin_diff}')
    print(f'Original playing speed difficulty: {cur_ps_diff}')
    print(f'Original polyphony difficulty: {cur_poly_diff}')

    return

    num_measures = util.get_number_of_measures_from_stream(score)

    min_fin_diff = cur_fin_diff
    min_ps_diff = cur_ps_diff
    min_poly_diff = cur_poly_diff

    num_iterations_without_an_update = 0
    while num_iterations_without_an_update < max_iterations_without_an_update and \
        (cur_fin_diff > desired_fingering_henle_rating + 0.5 or
        cur_ps_diff > desired_playing_speed_henle_rating + 0.5 or
        cur_poly_diff > desired_polyphony_henle_rating + 0.5):

        cur_chunk_idx = 0
        chunk_diff_stats = {}
        while cur_chunk_idx < (num_measures - (window_size_in_measures-1)):
            cur_chunk = util.get_measures_from_stream(score, cur_chunk_idx + 1,
                                                      window_size_in_measures)
            cur_chunk_fin_diff = get_fingering_prediction_from_model_with_stream(cur_chunk, fingering_pipeline,
                                                                                 discrete=False)[0]
            cur_chunk_ps_diff = get_playing_speed_prediction_from_model_with_stream(cur_chunk, playing_speed_pipeline,
                                                                                    discrete=False)[0]
            cur_chunk_poly_diff = get_polyphony_prediction_from_model_with_stream(cur_chunk, polyphony_pipeline,
                                                                                  discrete=False)[0]

            # TODO: Decide if I should compare to current overall difficulty rather than desired difficulty
            fin_delta = max(0, cur_chunk_fin_diff - desired_fingering_henle_rating + 1)
            ps_delta = max(0, cur_chunk_ps_diff - desired_playing_speed_henle_rating + 1)
            poly_delta = max(0, cur_chunk_poly_diff - desired_polyphony_henle_rating + 1)

            # if cur_fin_diff - desired_fingering_henle_rating < 0.5:
            #     fin_delta = 0
            # if cur_ps_diff - desired_playing_speed_henle_rating < 0.5:
            #     ps_delta = 0
            # if cur_poly_diff - desired_polyphony_henle_rating < 0.5:
            #     poly_delta = 0

            total_diff_delta = sum([fin_delta, ps_delta, poly_delta])
            print(f"Chunk {cur_chunk_idx} fingering diff: {cur_chunk_fin_diff}")
            # print(f"Chunk {cur_chunk_idx} fingering diff: {cur_chunk_fin_diff}")

            if total_diff_delta > 0:
                chunk_num_notes = util.number_notes_in_stream(cur_chunk)
                weight = total_diff_delta**d * chunk_num_notes**c

                chunk_diff_stats[cur_chunk_idx] = dict(fin_diff_delta=fin_delta,
                                                       poly_diff_delta=poly_delta,
                                                       ps_diff_delta=ps_delta,
                                                       weight=weight,
                                                       num_notes=chunk_num_notes,
                                                       chunk_stream=cur_chunk)
            cur_chunk_idx += 1

        if len(chunk_diff_stats) <= 0:
            print("Diff delta is 0!")
            num_iterations_without_an_update += 1
            break

        # ### V1: Choose chunk first
        # chunk_indices = list(chunk_diff_stats.keys())
        # chunk_weights = [c['weight'] for idx, c in chunk_diff_stats.items()]
        # idx_of_chunk_to_modify = random.choices(chunk_indices, chunk_weights, k=1)[0]
        # selected_chunk_data = chunk_diff_stats[idx_of_chunk_to_modify]
        #
        # print(f'Will modify chunk {idx_of_chunk_to_modify}...')
        #
        # aspect_choices = ['fingering', 'polyphony', 'playing_speed']
        # aspect_diff_deltas = [selected_chunk_data['fin_diff_delta'], selected_chunk_data['poly_diff_delta'],
        #                       selected_chunk_data['ps_diff_delta']]
        #
        # aspect_choice = random.choices(aspect_choices, aspect_diff_deltas, k=1)[0]


        ### V2: Choose aspect first
        aspect_choices = ['fingering', 'polyphony', 'playing_speed']
        aspect_diff_deltas = [max(0, cur_fin_diff - desired_fingering_henle_rating - 0.5),
                              max(0, cur_poly_diff - desired_polyphony_henle_rating - 0.5),
                              max(0, cur_ps_diff - desired_playing_speed_henle_rating - 0.5)]

        aspect_choice = random.choices(aspect_choices, aspect_diff_deltas, k=1)[0]

        print(f'Aspect diff deltas: {aspect_diff_deltas}')
        print(f'Aspect choice: {aspect_choice}')

        aspect_short_name = 'fin_diff_delta' if aspect_choice == 'fingering' else 'poly_diff_delta' if aspect_choice == 'polyphony' else 'ps_diff_delta'

        chunk_indices = list(chunk_diff_stats.keys())
        chunk_weights = [max(0, c['num_notes'] * c[aspect_short_name]) for idx, c in chunk_diff_stats.items()]
        print(chunk_weights)

        try:
            idx_of_chunk_to_modify = random.choices(chunk_indices, chunk_weights, k=1)[0]
        except ValueError:
            print('No notes removed this iteration (chunk weights are all too low)!')
            num_iterations_without_an_update += 1
            continue

        selected_chunk_data = chunk_diff_stats[idx_of_chunk_to_modify]

        print(f'Will modify chunk {idx_of_chunk_to_modify}...')

        print(f'Will attempt to reduce {aspect_choice} difficulty...')
        chunk_stream = selected_chunk_data['chunk_stream']
        start_measure = idx_of_chunk_to_modify + 1
        if aspect_choice == 'fingering':
            data = find_most_difficult_fingering_notes(score, start_measure, window_size_in_measures,
                                                       update_fingering_annotations=True)
        elif aspect_choice == 'polyphony':
            data = find_most_difficult_poly_chords_v2(score, start_measure, window_size_in_measures)
        elif aspect_choice == 'playing_speed':
            data = find_most_difficult_ps_notes(score, start_measure, window_size_in_measures)

        if (len(data['right']) == 0 and len(data['left']) == 0) or data['left'].get('value', 0) + data['right'].get('value', 0) <= 0:
            print('No notes removed this iteration!')
            num_iterations_without_an_update += 1
            continue
        else:
            part_note_count = OrderedDict()
            for part in chunk_stream.parts:
                part_note_count[part] = util.number_notes_in_part(part)

            right_note_count = part_note_count[list(part_note_count.keys())[0]]
            left_note_count = part_note_count[list(part_note_count.keys())[1]]
            print(f'right note count: {right_note_count}')
            print(f'left note count: {left_note_count}')
            print(f'right heuristic value: {data['right'].get('value', 0)}')
            print(f'left heuristic value: {data['left'].get('value', 0)}')

            if data['right'] == {}:
                note_to_remove, replacement_element = data['left']['note'], data['left']['replacement']
            elif data['left'] == {}:
                note_to_remove, replacement_element = data['right']['note'], data['right']['replacement']
            else:
                right_note_to_remove, right_replacement_element, right_value = data['right']['note'], data['right']['replacement'],  data['right']['value']
                left_note_to_remove, left_replacement_element, left_value = data['left']['note'], data['left']['replacement'], data['left']['value']
                note_to_remove, replacement_element = random.choices([(right_note_to_remove, right_replacement_element),
                                                                      (left_note_to_remove, left_replacement_element)],
                                                [right_value * right_note_count**c, left_value * left_note_count**c],
                                                k=1)[0]
            if note_to_remove is None:
                raise Exception("This should never happen!")

            hand = 'right' if note_to_remove == right_note_to_remove else 'left'
            print(f'Replacing {note_to_remove} with {replacement_element} from {hand} hand...')
            score.replace(note_to_remove, replacement_element, recurse=True)

            # padded_start_measure = max(1, start_measure - num_measures)
            # padded_end_measure = min(util.get_number_of_measures_from_stream(score) + 1, start_measure + num_measures*2)

            # TODO: Can I instead just updated padded chunk here?
            score = util.update_fingerings_for_score(score,
                                                     update_left=True,
                                                     update_right=True
                                                     )

            # Calculate new difficulties
            cur_fin_diff = get_fingering_prediction_from_model_with_stream(score, fingering_pipeline,
                                                                           discrete=False)[0]

            cur_ps_diff = get_playing_speed_prediction_from_model_with_stream(score, playing_speed_pipeline,
                                                                              discrete=False)[0]

            cur_poly_diff = get_polyphony_prediction_from_model_with_stream(score, polyphony_pipeline,
                                                                            discrete=False)[0]

            if aspect_choice == 'fingering':
                if cur_fin_diff < min_fin_diff:
                    print(
                        f"Current fingering diff ({cur_fin_diff}) IS less than minimum fingering diff ({min_fin_diff})!")
                    min_fin_diff = cur_fin_diff
                    num_iterations_without_an_update = 0
                else:
                    print(
                        f"Current fingering diff ({cur_fin_diff}) IS NOT less than minimum fingering diff ({min_fin_diff})!")
            elif aspect_choice == 'polyphony':
                if cur_poly_diff < min_poly_diff:
                    print(
                        f"Current poly diff ({cur_poly_diff}) IS less than minimum poly diff ({min_poly_diff})!")
                    min_poly_diff = cur_poly_diff
                    num_iterations_without_an_update = 0
                else:
                    print(
                        f"Current poly diff ({cur_poly_diff}) IS NOT less than minimum poly diff ({min_poly_diff})!")
            elif aspect_choice == 'playing_speed':
                if cur_ps_diff < min_ps_diff:
                    print(
                        f"Current ps diff ({cur_ps_diff}) IS less than minimum ps diff ({min_ps_diff})!")
                    min_ps_diff = cur_ps_diff
                    num_iterations_without_an_update = 0
                else:
                    print(
                        f"Current ps diff ({cur_ps_diff}) IS NOT less than minimum ps diff ({min_ps_diff})!")

            print(f'Current fingering difficulty: {cur_fin_diff}')
            print(f'Current playing speed difficulty: {cur_ps_diff}')
            print(f'Current polyphony difficulty: {cur_poly_diff}')

    if num_iterations_without_an_update >= max_iterations_without_an_update:
        print("Can no longer remove any notes to reduce score difficulty!")

    util.remove_existing_fingering_annotations_from_score(score, start_measure=1, num_measures=1000,
                                                          remove_from_right=True,
                                                          remove_from_left=True)

    score.write('musicxml', fp=output_score_file_path)


if __name__ == '__main__':
    #####################
    # Declare variables #
    #####################

    fingering_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                                '../difficulty_classification/fingering/resources/models/pipeline.pkl')
    polyphony_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                       '../difficulty_classification/polyphony/resources/models/pipeline.pkl')
    playing_speed_pipeline_file_path = os.path.join(os.path.dirname(__file__),
                                          '../difficulty_classification/playing_speed/resources/models/pipeline.pkl')

    fingering_pipeline = load_fingering_pipeline(filepath=fingering_pipeline_file_path)
    polyphony_pipeline = load_polyphony_pipeline(filepath=polyphony_pipeline_file_path)
    playing_speed_pipeline = load_playing_speed_pipeline(filepath=playing_speed_pipeline_file_path)

    desired_fingering_henle_rating : Literal[1, 2, 3, 4, 5, 6, 7, 8, 9] = 5
    desired_playing_speed_henle_rating : Literal[1, 2, 3, 4, 5, 6, 7, 8, 9] = 3
    desired_polyphony_henle_rating : Literal[1, 2, 3, 4, 5, 6, 7, 8, 9] = 3
    input_score_file_path = os.path.join(os.path.dirname(__file__),
                                         '../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/82.xml')


    # input_score_file_path = os.path.join(os.path.dirname(__file__),
    #                                      '../../resources/score_datasets/CIPI/scores/xmander_files/6038661.musicxml')

    random_seed = 42  # This allows for reproducibility
    random_seed_str = ''
    if random_seed is not None:
        random_seed_str = f'_randomseed{random_seed}_'
    output_score_file_path = os.path.join(os.path.dirname(__file__),
                                          'aspect_first_'
                                          f'fin_{desired_fingering_henle_rating}'
                                          f'_ps_{desired_playing_speed_henle_rating}'
                                          f'_poly_{desired_polyphony_henle_rating}'
                                          f'{random_seed_str}'
                                          f'_{os.path.basename(input_score_file_path)}')

    ###########################
    # Perform score reduction #
    ###########################

    for i in range(30, 80):
        print(f'Score {i}:')
        input_score_file_path = os.path.join(os.path.dirname(__file__),
                                             f'../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/{i}.xml')
        if os.path.exists(input_score_file_path):
            reduce_score_difficulty(input_score_file_path, output_score_file_path,
                                    desired_fingering_henle_rating=desired_fingering_henle_rating,
                                    desired_playing_speed_henle_rating=desired_playing_speed_henle_rating,
                                    desired_polyphony_henle_rating=desired_polyphony_henle_rating,
                                    fingering_pipeline=fingering_pipeline,
                                    playing_speed_pipeline=playing_speed_pipeline,
                                    polyphony_pipeline=polyphony_pipeline,
                                    already_has_fingering_annotations=False,
                                    random_seed=random_seed)
            print()



    okay_scores = [
      "m-19",
      "x-114",
      "x-198",
      "x-209",
      "x-210",
      "x-215",
      "x-227",
      "x-229",
      "x-242",
      "x-282",
      "x-288",
      "x-299",
      "x-323",
      "x-330",
      "m-14",
      "m-15",
      "m-18",
      "m-20",
      "m-22",
      "x-117",
      "x-122",
      "x-123",
      "x-132",
      "x-144",
      "x-155",
      "x-193",
      "x-205",
      "x-22",
      "x-228",
      "x-230",
      "x-232",
      "x-233",
      "x-237",
      "x-239",
      "x-241",
      "x-275",
      "x-276",
      "x-284",
      "x-291",
      "x-296",
      "x-300",
      "x-301",
      "x-312",
      "x-314",
      "x-327",
      "x-352",
      "x-353",
      "x-370",
      "x-372",
      "x-57",
      "x-74",
      "c-19",
      "c-20",
      "c-362",
      "c-364",
      "c-365",
      "m-12",
      "m-16",
      "m-17",
      "m-23",
      "m-24",
      "m-58",
      "x-134",
      "x-14",
      "x-156",
      "x-179",
      "x-180",
      "x-184",
      "x-194",
      "x-201",
      "x-213",
      "x-225",
      "x-245",
      "x-257",
      "x-262",
      "x-28",
      "x-29",
      "x-302",
      "x-305",
      "x-321",
      "x-328",
      "x-345",
      "x-35",
      "x-371",
      "x-374",
      "x-384",
      "x-385",
      "x-386",
      "x-67",
      "x-73",
      "x-80",
      "x-84",
      "x-87",
      "c-180",
      "c-192",
      "c-231",
      "c-246",
      "c-258",
      "c-260",
      "c-261",
      "c-290",
      "c-315",
      "c-363",
      "c-366",
      "c-367",
      "c-368",
      "c-369",
      "c-370",
      "c-371",
      "c-372",
      "c-373",
      "c-374",
      "m-103",
      "m-11",
      "m-115",
      "m-26",
      "m-32",
      "m-65",
      "m-67",
      "m-69",
      "m-95",
      "x-102",
      "x-112",
      "x-119",
      "x-128",
      "x-159",
      "x-168",
      "x-170",
      "x-188",
      "x-191",
      "x-195",
      "x-20",
      "x-203",
      "x-218",
      "x-236",
      "x-240",
      "x-248",
      "x-25",
      "x-251",
      "x-272",
      "x-274",
      "x-278",
      "x-295",
      "x-313",
      "x-318",
      "x-322",
      "x-325",
      "x-332",
      "x-336",
      "x-341",
      "x-343",
      "x-344",
      "x-369",
      "x-376",
      "x-391",
      "x-393",
      "x-396",
      "x-398",
      "x-402",
      "x-48",
      "x-49",
      "x-5",
      "x-60",
      "x-79",
      "x-85",
      "x-97",
      "c-199",
      "c-200",
      "c-201",
      "c-202",
      "c-220",
      "c-237",
      "c-240",
      "c-241",
      "c-243",
      "c-279",
      "c-281",
      "c-282",
      "c-284",
      "c-285",
      "c-286",
      "c-287",
      "c-288",
      "c-289",
      "c-291",
      "c-314",
      "c-337",
      "c-361",
      "m-10",
      "m-27",
      "m-28",
      "m-29",
      "m-30",
      "m-66",
      "x-103",
      "x-105",
      "x-110",
      "x-12",
      "x-125",
      "x-140",
      "x-146",
      "x-160",
      "x-161",
      "x-162",
      "x-171",
      "x-172",
      "x-18",
      "x-182",
      "x-189",
      "x-192",
      "x-197",
      "x-199",
      "x-2",
      "x-202",
      "x-222",
      "x-226",
      "x-235",
      "x-243",
      "x-249",
      "x-253",
      "x-259",
      "x-26",
      "x-266",
      "x-271",
      "x-273",
      "x-279",
      "x-307",
      "x-308",
      "x-319",
      "x-320",
      "x-324",
      "x-326",
      "x-33",
      "x-335",
      "x-354",
      "x-355",
      "x-36",
      "x-361",
      "x-362",
      "x-364",
      "x-365",
      "x-377",
      "x-378",
      "x-380",
      "x-381",
      "x-382",
      "x-383",
      "x-387",
      "x-389",
      "x-390",
      "x-392",
      "x-397",
      "x-4",
      "x-400",
      "x-43",
      "x-51",
      "x-55",
      "x-58",
      "x-6",
      "x-63",
      "x-8",
      "x-81",
      "x-86",
      "x-88",
      "x-96",
      "x-98",
      "c-1",
      "c-10",
      "c-187",
      "c-188",
      "c-190",
      "c-194",
      "c-195",
      "c-198",
      "c-233",
      "c-235",
      "c-236",
      "c-238",
      "c-242",
      "c-244",
      "c-247",
      "c-268",
      "c-294",
      "c-306",
      "c-313",
      "c-345",
      "c-351",
      "c-352",
      "c-360",
      "c-376",
      "c-377",
      "c-9",
      "m-1",
      "m-41",
      "x-10",
      "x-111",
      "x-113",
      "x-115",
      "x-120",
      "x-126",
      "x-13",
      "x-136",
      "x-139",
      "x-141",
      "x-142",
      "x-150",
      "x-152",
      "x-154",
      "x-163",
      "x-165",
      "x-173",
      "x-174",
      "x-178",
      "x-181",
      "x-185",
      "x-196",
      "x-204",
      "x-208",
      "x-211",
      "x-216",
      "x-217",
      "x-23",
      "x-238",
      "x-244",
      "x-246",
      "x-258",
      "x-260",
      "x-261",
      "x-265",
      "x-267",
      "x-27",
      "x-270",
      "x-283",
      "x-287",
      "x-290",
      "x-298",
      "x-3",
      "x-331",
      "x-333",
      "x-334",
      "x-337",
      "x-342",
      "x-347",
      "x-348",
      "x-351",
      "x-358",
      "x-359",
      "x-363",
      "x-366",
      "x-373",
      "x-395",
      "x-403",
      "x-50",
      "x-52",
      "x-61",
      "x-62",
      "x-64",
      "x-66",
      "x-7",
      "x-71",
      "x-72",
      "x-76",
      "x-83",
      "c-11",
      "c-12",
      "c-14",
      "c-15",
      "c-18",
      "c-189",
      "c-191",
      "c-193",
      "c-196",
      "c-197",
      "c-2",
      "c-214",
      "c-215",
      "c-216",
      "c-22",
      "c-234",
      "c-239",
      "c-24",
      "c-25",
      "c-266",
      "c-269",
      "c-27",
      "c-271",
      "c-274",
      "c-3",
      "c-304",
      "c-309",
      "c-327",
      "c-328",
      "c-329",
      "c-338",
      "c-342",
      "c-343",
      "c-346",
      "c-348",
      "c-355",
      "c-375",
      "c-5",
      "c-6",
      "m-54",
      "x-1",
      "x-108",
      "x-131",
      "x-151",
      "x-153",
      "x-157",
      "x-16",
      "x-166",
      "x-177",
      "x-186",
      "x-200",
      "x-250",
      "x-256",
      "x-268",
      "x-280",
      "x-286",
      "x-289",
      "x-316",
      "x-338",
      "x-340",
      "x-350",
      "x-356",
      "x-367",
      "x-47",
      "x-65",
      "x-70",
      "x-9",
      "x-90",
      "x-95",
      "c-13",
      "c-16",
      "c-17",
      "c-208",
      "c-213",
      "c-227",
      "c-229",
      "c-26",
      "c-264",
      "c-265",
      "c-272",
      "c-275",
      "c-30",
      "c-341",
      "c-347",
      "c-356",
      "x-127",
      "x-129",
      "x-263",
      "x-281",
      "x-292",
      "x-368",
      "x-375",
      "x-69",
      "x-89",
      "c-21",
      "c-23",
      "c-263",
      "c-273",
      "c-28",
      "c-29",
      "c-32",
      "c-332",
      "c-353",
      "x-100",
      "x-133",
      "x-147",
      "x-158",
      "x-169",
      "x-176",
      "x-252",
      "x-264",
      "x-34",
      "x-39",
      "x-45",
      "x-53"
    ]

    # CIPI
    # sort CIPI data by henle rating (ascending)
    import json
    # with open(os.path.join('../../resources/score_datasets/CIPI', 'index.json')) as f:
    #     data = json.load(f)
    #
    # sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))
    # for cipi_id, cipi_data in sorted_data.items():
    #     if 3 <= int(cipi_data['henle']) < 4:
    #         input_score_file_path = f'../../resources/score_datasets/CIPI/scores/{cipi_data['path']['1']}'
    #         if os.path.exists(input_score_file_path) and cipi_id in okay_scores:
    #             s = converter.parse(input_score_file_path)
    #             num_measures = util.get_number_of_measures_from_stream(s)
    #             if num_measures < 100:
    #                 try:
    #                     print(f'Score {cipi_id}...')
    #                     reduce_score_difficulty(input_score_file_path, output_score_file_path,
    #                                             desired_fingering_henle_rating=desired_fingering_henle_rating,
    #                                             desired_playing_speed_henle_rating=desired_playing_speed_henle_rating,
    #                                             desired_polyphony_henle_rating=desired_polyphony_henle_rating,
    #                                             fingering_pipeline=fingering_pipeline,
    #                                             playing_speed_pipeline=playing_speed_pipeline,
    #                                             polyphony_pipeline=polyphony_pipeline,
    #                                             already_has_fingering_annotations=False,
    #                                             random_seed=random_seed)
    #                 except:
    #                     print("Exception raised!")
    #                 print()
    #             else:
    #                 print(f"Score {cipi_id} only has {num_measures} measures! Skipping...")
    #         else:
    #             print(f"Input path does not exist for {cipi_id}'!")



