import copy

from music21 import articulations, bar, chord, converter, meter, stream, tempo, harmony

# TODO: Instead of extending PianoPlayer to add a `annotate_music21_score` function, should I just define that function
#   directly within this project?
from pianoplayer.core import annotate_music21_score


def remove_existing_fingering_annotations_from_score(score, start_measure=1, num_measures=None,
                                                     remove_from_right=True, remove_from_left=True):
    """
    Removes Fingering articulations from a score.
    If num_measures is provided, removes from start_measure to start_measure + num_measures (inclusive).
    If num_measures is None, removes from start_measure to the end of the score.

    Args:
        score (music21.stream.Score): The score to process.
        start_measure (int): The first measure number to include (1-indexed). Defaults to 1.
        num_measures (int or None): The number of measures to include from start_measure. If None, process to end.
    """
    for i, part in enumerate(score.parts):
        hand = 'right' if i == 0 else 'left'
        if hand == 'right' and remove_from_right is False:
            continue
        if hand == 'left' and remove_from_left is False:
            continue

        cur_measure_number = 1
        for measure in part.getElementsByClass(stream.Measure):
            if cur_measure_number - start_measure >= num_measures:
                break
            if cur_measure_number >= start_measure:
                for n in measure.flatten().notes:
                    if hasattr(n, 'articulations') and n.articulations:
                        n.articulations = [
                            art for art in n.articulations
                            if not isinstance(art, articulations.Fingering)
                        ]
            cur_measure_number += 1

    pass

def copy_fingering_annotations(original_score, target_score):
    """
    Copies fingering articulations from original_score to target_score.
    Assumes that the structure (parts, measures, notes) matches between both scores.

    Args:
        original_score (music21.stream.Score): Score with original fingering annotations.
        target_score (music21.stream.Score): Score to receive copied fingering annotations.
    """
    for orig_part, targ_part in zip(original_score.parts, target_score.parts):
        for orig_measure, targ_measure in zip(
            orig_part.getElementsByClass(stream.Measure),
            targ_part.getElementsByClass(stream.Measure)
        ):
            orig_notes = orig_measure.flatten().notes
            targ_notes = targ_measure.flatten().notes

            for orig_note, targ_note in zip(orig_notes, targ_notes):
                # remove existing fingering annotations
                if hasattr(targ_note, 'articulations'):
                    targ_note.articulations = [
                        art for art in targ_note.articulations
                        if not isinstance(art, articulations.Fingering)
                    ]

                # copy fingering articulation from original
                if hasattr(orig_note, 'articulations'):
                    for art in orig_note.articulations:
                        if isinstance(art, articulations.Fingering):
                            targ_note.articulations.append(articulations.Fingering(art.fingerNumber))



def number_notes_in_stream(music_stream):
    number_of_notes_in_stream = 0
    for i, part in enumerate(music_stream.parts):
        number_of_notes_in_stream += len(part.flatten().notes)
    return number_of_notes_in_stream

def number_notes_in_part(part):
    number_of_notes_in_part = len(part.flatten().notes)
    return number_of_notes_in_part


def get_number_of_measures_from_stream(stream):
    """
    Gets the total number of measures in a MusicXML file.

    Args:
        input_score_file_path: Path to the MusicXML file.

    Returns:
        The total number of measures in the score.
    """
    first_part = stream.parts[0]  # Assuming all parts have the same number of measures
    return len(first_part.getElementsByClass('Measure'))



def update_fingerings_for_score(score, start_measure=1, num_measures=None, update_left=False, update_right=False,
                                hand_size='M', depth=0):
    """
    Updates the fingerings for a specified chunk of measures in a score.

    Steps:
    1. Remove all existing fingering articulations from the target chunk.
    2. Extract (previous, current, next) chunk as a temporary score.
    3. Run `annotate_parsed_score()` on the temp score.
    4. Apply new fingerings back to the original score.

    Args:
        score: The music21 stream.Score object.
        chunk_start: The first measure of the current chunk.
        chunk_end: The last measure of the current chunk.

    Returns:
        The updated score with new fingerings applied.
        WARNING: This mutates the original score as well
    """

    if num_measures is None:
        num_measures = get_number_of_measures_from_stream(score)

    temp_score = get_measures_from_stream(score, 1, 1000)
    remove_existing_fingering_annotations_from_score(temp_score, start_measure=start_measure, num_measures=num_measures,
                                                     remove_from_right=update_right is True,
                                                     remove_from_left=update_left is True)
    extend_score_with_final_notes(temp_score, number_of_notes=10)
    annotate_music21_score(temp_score, start_measure=start_measure, n_measures=num_measures,
                           left_only=update_left and not update_right,
                           right_only=update_right and not update_left,
                           hand_size=hand_size,
                           depth=depth)

    return score


def get_measures_from_stream(original_score, start_measure, num_measures):
    """
    Extracts a contiguous slice of measures from a score stream.
    Preserves tempo and time signature markings without duplicating them.
    Avoids deepcopy to retain original object references.

    Args:
        original_score (music21.stream.Score): The original score.
        start_measure (int): 1-indexed position of the first measure to include.
        num_measures (int): Number of measures to include.

    Returns:
        music21.stream.Score: A new score stream containing the specified measures, tempo, and time signatures.
    """
    new_score = stream.Score()

    for part in original_score.parts:
        new_part = stream.Part()
        new_part.partName = part.partName

        all_measures = list(part.getElementsByClass(stream.Measure))
        start_idx = start_measure - 1
        end_idx = start_idx + num_measures
        selected_measures = all_measures[start_idx:end_idx]

        if not selected_measures:
            continue

        first_measure = selected_measures[0]
        first_offset = first_measure.offset

        # deal with tempo
        all_tempos = part.recurse().getElementsByClass(tempo.MetronomeMark)
        relevant_tempos = [t for t in all_tempos if t.offset <= first_offset]
        if relevant_tempos:
            latest_tempo = relevant_tempos[-1]
            tempo_already_included = any(
                latest_tempo in m.recurse().getElementsByClass(tempo.MetronomeMark)
                for m in selected_measures
            )
            if not tempo_already_included:
                new_part.insert(0, latest_tempo)

        # here, we handle the time signature
        all_time_sigs = part.recurse().getElementsByClass(meter.TimeSignature)
        relevant_time_sigs = [ts for ts in all_time_sigs if ts.offset <= first_offset]
        if relevant_time_sigs:
            latest_ts = relevant_time_sigs[-1]
            ts_already_included = any(
                latest_ts in m.recurse().getElementsByClass(meter.TimeSignature)
                for m in selected_measures
            )
            if not ts_already_included:
                new_part.insert(0, latest_ts)

        # append selected measures (retain original objects)
        for m in selected_measures:
            new_part.append(m)

        new_score.insert(0, new_part)

    new_score.makeMeasures(inPlace=True)
    return new_score


def convert_simultaneous_notes_to_chords(score):
    for part in score.parts:
        for measure in part.getElementsByClass(stream.Measure):
            offset_dict = {}

            for n in measure.flatten().notes:
                offset_dict.setdefault(n.offset, []).append(n)

            for offset, notes in offset_dict.items():
                if len(notes) > 1:
                    # create chord, and set its duration to the shortest note duration
                    min_duration = min(n.quarterLength for n in notes)
                    new_chord = chord.Chord(notes)
                    new_chord.quarterLength = min_duration

                    # now remove ea. note from its container
                    for n in notes:
                        removed = False
                        if measure.hasVoices():
                            for voice in measure.voices:
                                if n in voice:
                                    voice.remove(n)
                                    removed = True
                                    break
                        if not removed:
                            measure.remove(n)

                    # now we insert the new chord
                    measure.insert(offset, new_chord)

    return score




def get_note_ioi_mappings_by_part(score):
    # first, we get all of the info about where the tempo  changes
    tempos = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
    tempo_info = sorted([(t.offset, t.number if t.number is not None else int(round(t.numberSounding)), t.referent) for t in tempos], key=lambda x: x[0])

    # helper function ;)
    def get_current_tempo(offset):
        for i in range(len(tempo_info) - 1):
            if tempo_info[i][0] <= offset < tempo_info[i + 1][0]:
                return tempo_info[i]
        return tempo_info[-1]

    all_note_ioi_maps = {}

    for idx, part in enumerate(score.parts):
        part_id = idx
        note_ioi_map = {}

        notes_and_chords = [
            el for el in part.flatten().notes
            if not isinstance(el, harmony.ChordSymbol)
        ]

        if len(notes_and_chords) == 0:
            all_note_ioi_maps[part_id] = note_ioi_map
            continue

        notes_and_chords.sort(key=lambda n: n.offset)

        for i, note in enumerate(notes_and_chords):
            current_onset = note.offset

            # fetch the preceding onset (if any)
            if i > 0:
                prev_onset = notes_and_chords[i - 1].offset
                ioi_prev = current_onset - prev_onset
                tempo_prev = get_current_tempo(current_onset)
                seconds_prev = ioi_prev * (60 / tempo_prev[1]) / (tempo_prev[2].quarterLength if tempo_prev[2] else 1.0)
            else:
                seconds_prev = float(9999999)

            # get the subseq. onset (if any)
            if i < len(notes_and_chords) - 1:
                next_onset = notes_and_chords[i + 1].offset
                ioi_next = next_onset - current_onset
                tempo_next = get_current_tempo(current_onset)
                if tempo_next[1] is None:
                    pass
                seconds_next = ioi_next * (60 / tempo_next[1]) / (tempo_next[2].quarterLength if tempo_next[2] else 1.0)
            else:
                seconds_next = float(9999999)

            # use the min. of the two
            note_ioi_map[note] = min(seconds_prev, seconds_next)

        all_note_ioi_maps[part_id] = note_ioi_map

    return all_note_ioi_maps


def extend_score_with_final_notes(score, number_of_notes=10):
    for part in score.parts:
        notes_and_chords = [n for n in part.flatten().notes if not isinstance(n, harmony.ChordSymbol)]

        if len(notes_and_chords) == 0:
            continue  # skip this iteration if no chords

        # fetch last note & measure
        last_element = notes_and_chords[-1]
        last_measure = part.getElementsByClass('Measure')[-1]

        # get the time signature
        time_sig = last_measure.getTimeSignatures()[0] if last_measure.getTimeSignatures() else meter.TimeSignature('4/4')  # assume 4/4 if missing (not the best, but whatever)
        measure_length = time_sig.barDuration.quarterLength

        # templ. for new notes
        note_template = copy.deepcopy(last_element)
        note_template.duration.quarterLength = 0.5
        note_template.duration.type = 'quarter'

        # add new notes to new measures, wrapping properly
        current_measure = stream.Measure()
        current_measure.append(copy.deepcopy(time_sig))  # Include time signature in first new measure

        current_measure_duration = 0.0
        notes_added = 0

        while notes_added < number_of_notes:
            new_note = copy.deepcopy(last_element)

            if current_measure_duration + new_note.duration.quarterLength > measure_length:
                # finish current measure & start a new one
                part.append(current_measure)
                current_measure = stream.Measure()
                current_measure_duration = 0.0

            current_measure.append(new_note)
            current_measure_duration += new_note.duration.quarterLength
            notes_added += 1

        # append last measure if it has content
        if len(current_measure.notesAndRests) > 0:
            part.append(current_measure)

def count_repeats(score: stream.Score) -> int:
    """Count total repeat barlines (start and end) across all parts."""
    count = 0
    for part in score.parts:
        for measure in part.getElementsByClass(stream.Measure):
            # count the left barline repeat start
            if measure.leftBarline and isinstance(measure.leftBarline, bar.Repeat):
                count += 1
            # count the right barline repeat end
            if measure.rightBarline and isinstance(measure.rightBarline, bar.Repeat):
                count += 1
    return count

def expand_with_fallback(score: stream.Score, max_repeats=40) -> stream.Score:
    """
    Attempts to expand repeats in a score. If expansion fails due to malformed repeat
    structure, adds a repeat end barline to the last measure of each part and retries.
    """
    total_repeats = count_repeats(score)
    if total_repeats > max_repeats:
        print(f"Too many repeats ({total_repeats}), skipping expansion.")
        return score
    try:
        return score.expandRepeats()
    except Exception as e:
        print(f"Initial repeat expansion failed: {e}")
        print("Applying fallback fix: inserting repeat end barlines.")
        for part in score.parts:
            measures = list(part.getElementsByClass(stream.Measure))
            if measures:
                last_measure = measures[-1]
                if not (
                        last_measure.rightBarline and
                        isinstance(last_measure.rightBarline, bar.Repeat) and
                        last_measure.rightBarline.direction == 'end'
                ):
                    last_measure.rightBarline = bar.Repeat(direction='end')

        try:
            return score.expandRepeats()
        except Exception as e2:
            print(f"Second attempt failed: {e2}")
            print("Applying second fallback: inserting repeat start barlines.")
            for part in score.parts:
                measures = list(part.getElementsByClass(stream.Measure))
                if measures:
                    first_measure = measures[0]
                    if not (
                            first_measure.leftBarline and
                            isinstance(first_measure.leftBarline, bar.Repeat) and
                            first_measure.leftBarline.direction == 'start'
                    ):
                        first_measure.leftBarline = bar.Repeat(direction='start')

            try:
                return score.expandRepeats()
            except:
                print("Final attempt to expand failed. Using original score...")
                return score


def generate_updated_score_with_fingerings(input_score_file_path, output_score_file_path, d=0, size='M'):
    score = converter.parse(input_score_file_path)
    updated_score = update_fingerings_for_score(score, d, size)
    updated_score.write('musicxml', output_score_file_path)
