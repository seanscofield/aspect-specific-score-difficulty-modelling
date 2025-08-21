from music21 import converter, midi

def musicxml_to_midi(musicxml_path, midi_path):
    """
    Converts a MusicXML file to a MIDI file.

    Args:
        musicxml_path (str): The path to the input MusicXML file.
        midi_path (str): The path to the output MIDI file.
    """
    try:
        score = converter.parse(musicxml_path)
        midi_stream = midi.translate.streamToMidiFile(score)
        midi_stream.open(midi_path, 'wb')
        midi_stream.write()
        midi_stream.close()
        print(f"Successfully converted {musicxml_path} to {midi_path}")

    except Exception as e:
        print(f"Error converting {musicxml_path}: {e}")

# Example usage (replace with your file paths):
musicxml_file = '../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/100.xml'  # replace with your file path
midi_file = '../resources/100.mid' #replace with your file path

if __name__ == '__main__':
    musicxml_to_midi(musicxml_file, midi_file)