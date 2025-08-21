from collections import defaultdict

from music21 import converter, chord, harmony, key, note
import pandas as pd

from src import util


def count_piano_score_key_signature_accidentals(score):
    """
    Returns the number of accidentals in the key signature of a piano score.

    Args:
        score (music21.stream.Score): A music21 score, assumed to have a piano part.

    Returns:
        int: Number of sharps (positive) or flats (negative) in the key signature.
    """
    # Look for first occurring KeySignature in any part/staff
    for part in score.parts:
        key_sigs = part.recurse().getElementsByClass(key.KeySignature)
        if key_sigs:
            return key_sigs[0].sharps

    # If no explicit KeySignature found, try to infer from analysis
    try:
        ks = score.analyze('key')
        return ks.sharps
    except Exception:
        return 0  # fallback: assume no accidentals


def get_pitch_alteration_ratios(score):
    """
    Calculates the ratio of flat, sharp, and total altered pitches (sharps + flats)
    relative to all pitch instances in the given score.

    Args:
        score (music21.stream.Score): A music21 score object.

    Returns:
        dict: {
            'flat_ratio': float,
            'sharp_ratio': float,
            'accidental_ratio': float
        }
    """
    total_pitches = 0
    sharp_pitches = 0
    flat_pitches = 0

    for n in score.recurse().notes:
        if isinstance(n, chord.Chord):
            pitches = n.pitches
        elif isinstance(n, note.Note):
            pitches = [n.pitch]
        else:
            continue

        for p in pitches:
            total_pitches += 1
            acc = p.accidental
            if acc is not None:
                if acc.alter > 0:
                    sharp_pitches += 1
                elif acc.alter < 0:
                    flat_pitches += 1

    if total_pitches == 0:
        return {'flat_ratio': 0.0, 'sharp_ratio': 0.0, 'accidental_ratio': 0.0}

    return {
        'flat_ratio': flat_pitches / total_pitches,
        'sharp_ratio': sharp_pitches / total_pitches,
        'accidental_ratio': (flat_pitches + sharp_pitches) / total_pitches
    }

def get_addl_polyphony_features_from_score_stream(score_stream, onset_tolerance=0.05, window_size_quarters=2.0):
    hand_offsets = {'right': [], 'left': []}
    hand_notes_info = {'right': [], 'left': []}

    for part, hand in zip(score_stream.parts, ['right', 'left']):
        notes_and_chords = [n for n in part.flatten().notes if not isinstance(n, harmony.ChordSymbol)]
        for n in notes_and_chords:
            n_offset, n_duration = n.offset, n.quarterLength
            hand_offsets[hand].append(n_offset)
            hand_notes_info[hand].append((n_offset, n))

    # calc non-simultaneous onset ratio
    left_offsets = hand_offsets['left']
    right_offsets = hand_offsets['right']
    all_offsets = sorted(left_offsets + right_offsets)
    total_non_simul = total_valid = 0
    start = 0.0
    end = all_offsets[-1] + window_size_quarters if all_offsets else 0.0

    while start < end:
        l_win = [x for x in left_offsets if start <= x < start + window_size_quarters]
        r_win = [x for x in right_offsets if start <= x < start + window_size_quarters]
        if l_win and r_win:
            matched_l = set()
            matched_r = set()
            for i, lt in enumerate(l_win):
                for j, rt in enumerate(r_win):
                    if abs(lt - rt) <= onset_tolerance:
                        matched_l.add(i)
                        matched_r.add(j)
            non_simul = (len(l_win) - len(matched_l)) + (len(r_win) - len(matched_r))
            total_non_simul += non_simul
            total_valid += len(l_win) + len(r_win)
        start += window_size_quarters

    non_simul_ratio = total_non_simul / total_valid if total_valid > 0 else 0.0

    # calc hand independence index
    sim_pairs = 0
    mismatched_pairs = 0
    for l_time, l_el in hand_notes_info['left']:
        for r_time, r_el in hand_notes_info['right']:
            if abs(l_time - r_time) <= onset_tolerance:
                sim_pairs += 1
                l_size = len(l_el.pitches) if isinstance(l_el, chord.Chord) else 1
                r_size = len(r_el.pitches) if isinstance(r_el, chord.Chord) else 1
                if l_size != r_size:
                    mismatched_pairs += 1
    hand_independence_index = mismatched_pairs / sim_pairs if sim_pairs > 0 else 0.0

    return non_simul_ratio, hand_independence_index

def get_misc_features_from_score_stream(score):
    num_accidentals_in_signature = count_piano_score_key_signature_accidentals(score)
    pitch_alteration_ratios = get_pitch_alteration_ratios(score)
    flat_ratio = pitch_alteration_ratios['flat_ratio']
    sharp_ratio = pitch_alteration_ratios['sharp_ratio']
    accidental_ratio = pitch_alteration_ratios['accidental_ratio']
    non_simul_ratio, hand_independence_index = get_addl_polyphony_features_from_score_stream(score)

    data = dict(
        num_accidentals_in_signature=num_accidentals_in_signature,
        abs_num_accidentals_in_signature=abs(num_accidentals_in_signature),
        flat_ratio=flat_ratio,
        sharp_ratio=sharp_ratio,
        accidental_ratio=accidental_ratio,
        non_simultaneous_onset_ratio=non_simul_ratio,
        hand_independence_index=hand_independence_index
    )

    return pd.DataFrame([data])


def get_misc_features_from_score_file(input_score_file_path):
    score = converter.parse(input_score_file_path)
    score = util.convert_simultaneous_notes_to_chords(score)
    score = util.expand_with_fallback(score, max_repeats=50)
    return get_misc_features_from_score_stream(score)
