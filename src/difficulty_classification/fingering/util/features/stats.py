from typing import Literal

from music21 import bar, chord, converter, note, stream
import numpy as np

from src import util

# each of the keys on a piano is either a white key (1) or black key (0).
white_key_pattern = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0,
                     1, 0, 1, 1]

# Helper function to check if a note is a white key
def _is_white_key(note):
    return white_key_pattern[note] == 1

# mapping of pitch (key index on piano) to white key index. If a pitch corresponds to a black key, then its white key
# index will have a ".5" in it (e.g., 1.5)
pitch_to_white_key_index = {}
cur_white_key_idx = 0
for pitch in range(len(white_key_pattern)):
    if _is_white_key(pitch):
        pitch_to_white_key_index[pitch] = cur_white_key_idx
        cur_white_key_idx += 1
    else:
        pitch_to_white_key_index[pitch] = cur_white_key_idx - 0.5

def _calculate_base_cost(pitch_a, pitch_b):
    # base cost is the magnitude of the difference in the white key indices between two pitches
    return np.abs(pitch_to_white_key_index[pitch_a] - pitch_to_white_key_index[pitch_b])

def _find_nearby_note_of_same_color(note, offset):
    is_white = _is_white_key(note)
    count = 0
    for idx in range(note + np.sign(offset), note + (offset*4), np.sign(offset)):
        if idx < 0:
            return 0
        elif idx > 87:
            return 87
        elif white_key_pattern[idx] == is_white:
            count += 1
            if count == np.abs(offset):
                return idx


def _get_finger_resting_positions(note, finger, hand: Literal["left", "right"]):
    """Estimate where the other fingers would naturally rest when a given finger plays a note.

    Args:
        note (int): The note being played (0 to 87, representing the 88 keys).
        finger (int): The finger playing the note (1 = thumb, 5 = pinky).

    Returns:
        dict: A dictionary mapping each finger (1 to 5) to its estimated resting position.
    """
    resting_positions = {}

    for f in range(1, 6):
        if f == finger:
            resting_positions[f] = note
        else:
            try:
                offset = f - finger if hand == "right" else finger - f
            except:
                pass
            f_note_idx = _find_nearby_note_of_same_color(note, offset)
            resting_positions[f] = f_note_idx

    return resting_positions


def get_finger_transition_costs(note_finger_pairs, hand: Literal["left", "right"]):
    costs = []
    finger_resting_positions = None
    for note, finger in note_finger_pairs[hand]:
        if finger_resting_positions is None:
            costs.append(0)
            if finger is not None:  # This should always be true
                finger_resting_positions = _get_finger_resting_positions(note, finger, hand)
        else:
            if finger is None:  # This should never really happen
                pass
            else:
                prev_note = finger_resting_positions[finger]
                base_cost = _calculate_base_cost(prev_note, note)
                costs.append(base_cost)
                finger_resting_positions = _get_finger_resting_positions(note, finger, hand)
    return costs


def get_note_finger_pairs_from_stream(score):
    """
    Extracts note index (piano key index 0-87), fingering, and hand from a music score.

    Args:
        input_score_file_path: Path to the music score file.

    Returns:
        A dictionary containing lists of (note_index, fingering) tuples for each hand ('right', 'left').
    """
    notes_and_fingers = {'right': [], 'left': []}

    for part, hand in zip(score.parts, ['right', 'left']):
        elements = part.flatten().notesAndRests

        for element in elements:
            if isinstance(element, note.Note):
                note_index = element.pitch.ps - 21  # Calculate piano key index
                try:
                    fingering = element.articulations[0].fingerNumber  # Should I check if fingering is in a different articulation?
                    notes_and_fingers[hand].append((int(note_index), fingering))
                except (AttributeError, IndexError):
                    pass  # No fingering (in this naive implementation, we skip these instances)

            elif isinstance(element, chord.Chord):
                # Sort notes in chord by pitch (low to high)
                sorted_notes = sorted(element.notes, key=lambda n: n.pitch.ps)
                chord_fingering = element.articulations
                for i, note_in_chord in enumerate(sorted_notes):
                    note_index = note_in_chord.pitch.ps - 21
                    try:
                        fingering = chord_fingering[i].fingerNumber
                        notes_and_fingers[hand].append((int(note_index), fingering))
                    except (AttributeError, IndexError):
                        pass  # No fingering (in this naive implementation, we skip these instances)

    return notes_and_fingers


def get_note_finger_pairs(input_score_file_path):
    """
    Extracts note index (piano key index 0-87), fingering, and hand from a music score.

    Args:
        input_score_file_path: Path to the music score file.

    Returns:
        A dictionary containing lists of (note_index, fingering) tuples for each hand ('right', 'left').
    """
    score = converter.parse(input_score_file_path)
    score = util.expand_with_fallback(score, max_repeats=50)
    return get_note_finger_pairs_from_stream(score)

