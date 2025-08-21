# from hand_displacement import classification as hd_classification
from playing_speed import _classification as ps_classification
from polyphony import _classification as poly_classification
from fingering import _classification as f_classification

missing_scores = [43, 44, 55, 65, 68, 127]
scores_missing_tempos = [71, 109, 145, 141, 144, 146, 148, 153]

# TODO: Update this to work with CIPI as well

train_ids = [i for i in list(range(1, 154)) if i not in missing_scores]
test_ids = [i for i in list(range(1, 154)) if i not in missing_scores]

# The training set for playing speed must exclude scores that don't have tempos
ps_train_ids = [i for i in list(range(1, 154)) if i not in scores_missing_tempos and i not in missing_scores]
ps_test_ids = [i for i in list(range(1, 154)) if i not in scores_missing_tempos and i not in missing_scores]

# hd_predictions = hd_classification.get_predictions(train_ids=train_ids, test_ids=test_ids, use_henle_rating=True)
ps_predictions = ps_classification.get_predictions(train_ids=ps_train_ids, test_ids=ps_test_ids, use_henle_rating=False)
f_predictions = f_classification.get_predictions(train_ids=train_ids, test_ids=test_ids, use_henle_rating=False)
poly_predictions = poly_classification.get_predictions(train_ids=train_ids, test_ids=test_ids, use_henle_rating=False)



# TODO: Instead of training using the entire dataset, should I train using all data except the id I want to compare results for?
if __name__ == '__main__':
    # for score, ps_pred in ps_predictions.items():
    #     if score in hd_predictions:
    #         hd_pred = hd_predictions[score]
    #         if abs(ps_pred - hd_pred) > 1:
    #             print(f'(Score {score}) Speed: {ps_pred}, Displacement: {hd_pred}')

    # for score, hd_pred in hd_predictions.items():
    #     if score in f_predictions:
    #         f_pred = f_predictions[score]
    #         if abs(hd_pred - f_pred) > 1:
    #             print(f'(Score {score}) Displacement: {hd_pred}, Fingering: {f_pred}')

    for score, poly_pred in poly_predictions.items():
        if score in f_predictions:
            f_pred = f_predictions[score]
            if abs(poly_pred - f_pred) > 0:
                print(f'(Score {score}) Poly: {poly_pred}, Fingering: {f_pred}')

    for score, f_pred in f_predictions.items():
        if score in ps_predictions:
            ps_pred = ps_predictions[score]
            if abs(f_pred - ps_pred) > 0:
                print(f'(Score {score}) Fingering: {f_pred}, Speed: {ps_pred}')

    for score, ps_pred in ps_predictions.items():
        if score in poly_predictions:
            poly_pred = poly_predictions[score]
            if abs(ps_pred - poly_pred) > 0:
                print(f'(Score {score}) Speed: {ps_pred}, Polyphony: {poly_pred}')

# (Score 82) Poly: 2, Fingering: 0
# (Score 88) Poly: 0, Fingering: 2
# (Score 92) Poly: 0, Fingering: 2
# (Score 123) Poly: 0, Fingering: 2
# (Score 125) Poly: 0, Fingering: 2
# (Score 137) Poly: 0, Fingering: 2
# (Score 145) Poly: 0, Fingering: 2
# (Score 47) Fingering: 0, Speed: 2
# (Score 53) Fingering: 0, Speed: 2
# (Score 107) Fingering: 2, Speed: 0
# (Score 47) Speed: 2, Polyphony: 0
# (Score 53) Speed: 2, Polyphony: 0
# (Score 92) Speed: 2, Polyphony: 0
# (Score 103) Speed: 2, Polyphony: 0
# (Score 110) Speed: 0, Polyphony: 2
# (Score 137) Speed: 2, Polyphony: 0
