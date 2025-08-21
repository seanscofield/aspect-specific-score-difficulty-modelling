# import pickle
# import matplotlib.pyplot as plt
# from music21 import converter, harmony, tempo
# import numpy as np
#
# def get_ioi_lists(score):
#     score = score.expandRepeats()  # Expand repeat sections
#
#     # Extract all tempo changes with their offsets
#     tempos = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
#
#     # Sort tempos by their offset (onset)
#     tempo_info = sorted([(t.offset, t.number, t.referent) for t in tempos], key=lambda x: x[0])
#
#     def get_current_tempo(offset):
#         """Find the active tempo at any given offset."""
#         for i in range(len(tempo_info) - 1):
#             if tempo_info[i][0] <= offset < tempo_info[i + 1][0]:
#                 return tempo_info[i]
#         return tempo_info[-1]
#
#     # Assume 2 parts (one right & one left hand part)
#     ioi_data = {'right': [], 'left': []}
#     for part, hand in zip(score.parts, ['right', 'left']):
#
#         # Flatten the part and filter out chord symbols
#         notes_and_chords = [
#             element for element in part.flatten().notes
#             if not isinstance(element, harmony.ChordSymbol)
#         ]
#
#         for i in range(len(notes_and_chords) - 1):
#             onset1 = notes_and_chords[i].offset
#             onset2 = notes_and_chords[i + 1].offset
#             ioi_in_beats = onset2 - onset1
#
#             # Get the tempo in effect for the current interval
#             current_tempo = get_current_tempo(onset1)
#
#             bpm = current_tempo[1]  # bpm
#             beat_unit = current_tempo[2]  # Note value (e.g. quarter, half)
#
#             # Convert beat unit to quarter note lengths
#             if beat_unit is None:
#                 beat_unit_in_quarters = 1.0  # Default to quarter note if unspecified
#             else:
#                 beat_unit_in_quarters = beat_unit.quarterLength
#
#             seconds_per_beat = 60 / bpm  # Calculate duration of a beat at this tempo
#             seconds_per_quarter_note = seconds_per_beat / beat_unit_in_quarters
#             ioi_in_seconds = ioi_in_beats * seconds_per_quarter_note
#             if (ioi_in_seconds != 0):  # to avoid division by 0 errors later on
#                 ioi_data[hand].append(ioi_in_seconds)
#
#     return ioi_data['left'], ioi_data['right']
#
#
# # Function to process multiple MusicXML files and calculate their playing speeds
# def plot_playing_speeds(scores, playing_speeds, title=''):
#     plt.figure(figsize=(10, 6))
#     plt.bar(scores, playing_speeds, color='skyblue')
#     plt.xlabel('Scores')
#     plt.ylabel('Notes/sec')
#     plt.title(title)
#     plt.xticks(rotation=45)
#     plt.tight_layout()
#     plt.show()
#
#
# ioi_list_cache = {}
# def get_playing_speeds(file_path, percentiles=[50, 95], hands=['right', 'left'], include_avg=True, ioi_cache_path=None):
#     global ioi_list_cache
#     if not ioi_list_cache and ioi_cache_path and ioi_cache_path.is_file():
#         with ioi_cache_path.open('rb') as file:
#             ioi_list_cache = pickle.load(file)
#         print("Existing IOIs loaded!")
#
#     if file_path in ioi_list_cache:
#         ioi_list_left, ioi_list_right = ioi_list_cache[file_path]
#     else:
#         score = converter.parse(file_path)
#         ioi_list_left, ioi_list_right = get_ioi_lists(score)
#         ioi_list_cache[file_path] = (ioi_list_left, ioi_list_right)
#         # Save the dictionary to a file
#         if ioi_cache_path:
#             with open(ioi_cache_path, 'wb') as file:
#                 pickle.dump(ioi_list_cache, file)
#
#     ioi_list_dict = {'left': ioi_list_left, 'right': ioi_list_right}
#     speeds = {'left': {}, 'right': {}}
#     for percentile in percentiles:
#         for hand in hands:
#             speed = 1 / np.percentile(ioi_list_dict[hand], 100 - percentile)
#             speeds[hand][percentile] = speed
#     if include_avg:
#         for hand in hands:
#             speed = 1 / np.mean(ioi_list_dict[hand])
#             speeds[hand]['avg'] = speed
#
#     return speeds
#
#
