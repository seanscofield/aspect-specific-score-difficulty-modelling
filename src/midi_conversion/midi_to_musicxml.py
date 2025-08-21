from music21 import converter, musicxml


def midi_to_musicxml(midi_filepath, musicxml_filepath):
    """
    Converts a MIDI file to a MusicXML file.

    Args:
        midi_filepath (str): The path to the input MIDI file.
        musicxml_filepath (str): The path to save the output MusicXML file.
    """
    try:
        # Load the MIDI file using music21's converter
        midi_stream = converter.parse(midi_filepath)

        # Write the stream to a MusicXML file
        midi_stream.write('musicxml', musicxml_filepath)

        print(f"Successfully converted '{midi_filepath}' to '{musicxml_filepath}'")

    except Exception as e:
        print(f"An error occurred during conversion: {e}")

if __name__ == '__main__':
    # Example usage:
    midi_file = "/Users/seanscofield/Downloads/VUB/2024-2025/Thesis/POP909-Dataset/POP909/001/versions/001-v1.mid"  # Replace with the actual path to your MIDI file
    musicxml_file = "001-v1.xml"

    # Create a dummy MIDI file for testing if you don't have one readily available
    # try:
    #     from music21 import stream, note
    #     s = stream.Stream()
    #     s.append(note.Note('C4', quarterLength=1.0))
    #     s.append(note.Note('D4', quarterLength=0.5))
    #     s.append(note.Note('E4', quarterLength=0.5))
    #     s.write('midi', midi_file)
    #     print(f"Created a dummy MIDI file at '{midi_file}' for testing.")
    # except ImportError:
    #     print("Could not create a dummy MIDI file as music21 is not fully imported. Please provide a valid MIDI file.")
    #     midi_file = None

    if midi_file:
        midi_to_musicxml(midi_file, musicxml_file)