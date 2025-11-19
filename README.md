# Aspect-specific piano score difficulty classification & reduction

This repo contains the code for my thesis on aspect-specific piano score difficulty classification and reduction. If you really only want to know how to generate ML features (for playing speed, finger displacement, and polyphony) for a single MusicXML file, you can skip to the bottom of this readme :)

At a high level, the repo contains:
1. MKD and CIPI piano score data sets (in the top-level *resources/* directory)
2. Python code related to difficulty classification (in *src/difficulty_classification/* directory)
3. Python code related to score difficulty reduction (in *src/difficulty_reduction/* directory)

## Structure of Difficulty Classification Source Code

The difficulty classification source code directory currently contains one directory for each difficulty aspect I chose to focus on (it also includes a few other python scripts that are less important to discuss here).

Each difficulty aspect's directory follows the same structure. Namely, they each contain:
1. A *resources/* directory for non-python files (e.g., csv files, pickled models, etc.)
2. A *util/* directory for python files containing functions that aren't meant to be **used by *other* python scripts** (rather than directly being run themselves).
3. A *scripts/* directory for various python files that are meant to be directly run for some purpose. Often, these scripts import various functions from the *util/* directory in order to carry out their purpose.

There is also a `src/util.py` file that contains music21-related helper functions (which are leveraged throughout the repo).

In any case, perhaps the most relevant example of how each aspect-specific difficulty classification works in practice is the `scripts/generate_features_csvs.py` file. When this python file is executed, it imports a function defined in one of the `utils/` files (the function can generate ML features from a MusicXML file) and uses this function to generate ML features for each of the MusicXML files in the CIPI and MKD data sets, and to create CSV files containing those features (these CSV files get stored in the `resources/` directory.

## How I Used The Various Scripts in Each `scripts/` Directory

For each of the difficulty aspects, I had a script for each of the following steps:

0. (For the finger difficulty aspect only) Run a script to generate finger annotations. Specifically, this script was responsible for running the `pianoplayer`  program on each of the original MusicXML files in order to produce a new MusicXML file containing fingering annotations.
1. Run a script to generate the ML features for the MKD and CIPI scores, and store them in CSV files.
2. Run a script to train a ML model using those CSV files (and either save that model to a pickle file or analyze the accuracy of the model).

## How to Generate ML Feature for a Single MusicXML File

Within each of the difficulty aspect directories within `src/difficulty_classification/` (fingering, playing_speed, polyphony), there is a `util/features/extractor.py` file. This file contains a function called "get_features_from_score_file_path" that can be used to generate a pandas data frame containing the ML features for the specified MusicXML file.

Ultimately, I realize that the structure of this repo is not super easy to follow. This is mainly due to my focusing on making things easier for myself to run rather than making things easier for others to run and to understand 😅. If nothing else, the extraction code described above can be leveraged on its own (and most of the rest of the code in this repo can be ignored).

Lastly, for the record, I used PyCharm while working on this repo, which I found to be very helpful in terms of being able to easily run the various scripts/functions/etc. within this project directly from within the IDE.

