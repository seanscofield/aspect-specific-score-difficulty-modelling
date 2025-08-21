import joblib
import os
import warnings


warnings.filterwarnings("ignore", message=".*If you are loading a serialized model.*")

def load_pipeline(filepath):
    return joblib.load(filepath)

def save_pipeline(pipeline, filepath, overwrite=False):
    if os.path.exists(filepath):
        if overwrite is True:
            print(f'Existing pipeline file "{filepath}" found, overwriting...')
            os.remove(filepath)
        else:
            print(f'Existing pipeline file "{filepath}". Will not overwrite!')
            return

    if overwrite is True or not os.path.exists(filepath):
        print(f'Saving pipeline to "{filepath}"...')
        joblib.dump(pipeline, filepath)
        print(f'Pipeline successfully saved!')
