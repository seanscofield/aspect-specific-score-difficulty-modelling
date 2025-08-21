import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split


# declare file paths
mkd_henle_ratings_csv_file = 'henle_ratings_mkd.csv'
cipi_music_xml_folder = 'CIPI/'


def load_json_ids(path):
    with open(path) as f:
        return set(json.load(f))

def save_json_ids(path, ids):
    with open(path, "w") as f:
        json.dump(sorted(list(ids)), f, indent=2)

def create_stratified_split(score_ids, labels, ids_to_exclude, test_size=0.2, random_state=42):
    # filter out scores to be excluded
    filtered = [(sid, label) for sid, label in zip(score_ids, labels) if sid not in ids_to_exclude]
    filtered_ids, filtered_labels = zip(*filtered)

    _, test_ids, _, test_labels = train_test_split(
        filtered_ids,
        filtered_labels,
        test_size=test_size,
        stratify=filtered_labels,
        random_state=random_state,
        shuffle=True
    )

    return set(test_ids)


def get_mkd_ids_and_labels(henle_rating=True):
    # This fn returns a dictionary whose keys are mkd ids and whose values are either henle ratings or
    #  mkd 3-class ratings.

    df = pd.read_csv(
        mkd_henle_ratings_csv_file,
        sep=';',
        names=['id', 'title', 'henle_rating'],
        dtype={'id': int, 'title': str, 'henle_rating': int},
        skiprows=1
    )

    def assign_mkd_rating(identifier):
        if 1 <= identifier < 67:
            return 0
        elif 67 <= identifier < 122:
            return 1
        else:
            return 2

    df['mkd_rating'] = df['id'].apply(assign_mkd_rating)

    # Create dictionary: {score_id: rating}
    if henle_rating:
        return {f"{row.id}": row.henle_rating for _, row in df.iterrows()}
    else:
        return {f"{row.id}": row.mkd_rating for _, row in df.iterrows()}


def get_cipi_ids_and_labels():
    # This fn returns a dictionary whose keys are cipi ids and whose values are henle ratings

    with open(os.path.join(cipi_music_xml_folder, 'index.json')) as f:
        data = json.load(f)

    # sort CIPI data by henle rating (ascending)
    sorted_data = dict(sorted(data.items(), key=lambda item: item[1]['henle']))

    return {score_id: entry['henle'] for score_id, entry in sorted_data.items()}


mkd_ids_and_3_class_labels = get_mkd_ids_and_labels(henle_rating=False)
mkd_ids_and_9_class_labels = get_mkd_ids_and_labels(henle_rating=True)
cipi_ids_and_9_class_labels = get_cipi_ids_and_labels()

mkd_ids_to_exclude = load_json_ids("exclusions/exclude_mkd.json")
cipi_ids_to_exclude = load_json_ids("exclusions/exclude_cipi.json")
combined_ids_to_exclude = mkd_ids_to_exclude | cipi_ids_to_exclude

num_repeats = 5
for i in range(num_repeats):
    # MKD 3-class
    test_mkd_3_class = create_stratified_split(mkd_ids_and_3_class_labels.keys(), mkd_ids_and_3_class_labels.values(),
                                               mkd_ids_to_exclude, random_state=i)
    save_json_ids(f"test_splits/mkd_3_class/split_{i}.json", test_mkd_3_class)

    # MKD 9-class
    test_mkd_9_class = create_stratified_split(mkd_ids_and_9_class_labels.keys(), mkd_ids_and_9_class_labels.values(),
                                               mkd_ids_to_exclude, random_state=i)
    save_json_ids(f"test_splits/mkd_9_class/split_{i}.json", test_mkd_9_class)

    # CIPI 9-class
    test_cipi = create_stratified_split(cipi_ids_and_9_class_labels.keys(), cipi_ids_and_9_class_labels.values(),
                                        cipi_ids_to_exclude, random_state=i)
    save_json_ids(f"test_splits/cipi/split_{i}.json", test_cipi)

    # Combined 9-class
    combined_ids_and_9_class_labels = mkd_ids_and_9_class_labels | cipi_ids_and_9_class_labels
    test_combined = create_stratified_split(combined_ids_and_9_class_labels.keys(),
                                            combined_ids_and_9_class_labels.values(),
                                            combined_ids_to_exclude, random_state=i)
    save_json_ids(f"test_splits/combined/split_{i}.json", test_combined)
