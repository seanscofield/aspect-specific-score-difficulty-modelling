import json
import os

from music21 import converter

from src import util

# Specify the directories where the original MKD & CIPI data sets reside, and the directories where we should save
# annotated score files to.
mkd_scores_xml_folder = '../../../../resources/score_datasets/Mikrokosmos-difficulty/musicxml/'
mkd_scores_with_fingering_dir = '../resources/datasets/mkd_scores_with_finger_annot_d0_M/'
cipi_music_xml_folder = '../../../../resources/score_datasets/CIPI/'
cipi_scores_with_fingering_dir = '../resources/datasets/cipi_scores_with_finger_annot_d0_M/'

def generate_updated_score_file_with_fingering_annotations(input_score_file_path, output_score_file_path,
                                                           overwrite=False, hand_size='M', depth=0):
    if os.path.exists(input_score_file_path):
        if os.path.exists(output_score_file_path):
            if overwrite is True:
                print(f'Overwriting annotated score file...')
                score = converter.parse(input_score_file_path)
                score = util.update_fingerings_for_score(score, update_left=True, update_right=True,
                                                         hand_size=hand_size, depth=depth)
                score.write('musicxml', fp=output_score_file_path)
            else:
                print(f'Annotated score file already exists! Will skip!')
        else:
            score = converter.parse(input_score_file_path)
            score = util.update_fingerings_for_score(score, update_left=True, update_right=True, hand_size=hand_size,
                                                     depth=depth)
            score.write('musicxml', fp=output_score_file_path)
    else:
        raise FileNotFoundError(f'Input score file not found: {input_score_file_path}')


# Generate an annotated score file for all MKD scores
def generate_mkd_scores_with_fingering_annotations(overwrite=False, hand_size='M', depth=0):
    if not os.path.exists(mkd_scores_with_fingering_dir):
        print('Creating directory to store mkd scores updated to have fingering annotations from PianoPlayer...')
        os.mkdir(mkd_scores_with_fingering_dir)

    for mkd_id in range(1, 154):
        print(f'Processing mkd score {mkd_id}...')
        input_score_file_path = os.path.join(os.path.dirname(__file__), mkd_scores_xml_folder, f'{mkd_id}.xml')
        if not os.path.exists(input_score_file_path):
            print(f'Skipping {mkd_id} because it doesn\'t have a musicxml file!')
            continue
        output_score_file_path = os.path.join(os.path.dirname(__file__), mkd_scores_with_fingering_dir, f'{mkd_id}.xml')
        generate_updated_score_file_with_fingering_annotations(input_score_file_path, output_score_file_path, overwrite,
                                                               hand_size=hand_size, depth=depth)
# Generate an annotated score file for all CIPI scores
def generate_cipi_scores_with_fingering_annotations(overwrite=False, hand_size='M', depth=0):
    if not os.path.exists(cipi_scores_with_fingering_dir):
        print('Creating directory to store cipi scores updated to have fingering annotations from PianoPlayer...')
        os.mkdir(cipi_scores_with_fingering_dir)

    with open(os.path.join(cipi_music_xml_folder, 'index.json')) as f:
        data = json.load(f)

    sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))

    for cipi_id, item in sorted_data.items():
        print(f'Processing cipi score {cipi_id}...')
        input_score_file_path = os.path.join(cipi_music_xml_folder, 'scores', item['path']['1'])
        input_score_file_path = os.path.join(os.path.dirname(__file__), input_score_file_path)
        output_score_file_path = os.path.join(os.path.dirname(__file__), cipi_scores_with_fingering_dir, f'{cipi_id}.xml')
        try:
            generate_updated_score_file_with_fingering_annotations(input_score_file_path, output_score_file_path,
                                                                   overwrite, hand_size=hand_size, depth=depth)
        except Exception as e:
            print(f"Exception occurred when processing {cipi_id}:", e)


if __name__ == '__main__':
    # generate_mkd_scores_with_fingering_annotations(overwrite=True, hand_size='M', depth=0)
    generate_cipi_scores_with_fingering_annotations(overwrite=False, hand_size='M', depth=0)
