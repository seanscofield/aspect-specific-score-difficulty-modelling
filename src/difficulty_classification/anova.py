from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

import data_loader_util


missing_scores = [43, 44, 55, 65, 68, 127]
scores_missing_tempos = [71, 109, 145, 141, 144, 146, 148, 153]

train_ids = [i for i in list(range(1, 154)) if i not in missing_scores]
test_ids = [i for i in list(range(1, 154)) if i not in missing_scores]

# The training set for playing speed must exclude scores that don't have tempos
ps_train_ids = [i for i in list(range(1, 154)) if i not in scores_missing_tempos and i not in missing_scores]
ps_test_ids = [i for i in list(range(1, 154)) if i not in scores_missing_tempos and i not in missing_scores]


def anova(train_ids, use_henle_rating=False, dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)

    # Dynamically select all remaining feature columns
    feature_columns = feature_dataframe.columns.difference(['mkd_rating', 'henle_rating', 'id', 'title'])

    # Selecting data
    X_train = feature_dataframe.loc[train_ids, feature_columns]

    if use_henle_rating:
        y_train = feature_dataframe.loc[train_ids, 'henle_rating']
    elif dataset == "mkd":
        y_train = feature_dataframe.loc[train_ids, 'mkd_rating']
    else:
        raise Exception('Cannot have `use_henle_rating`=False and `dataset`!="mkd"')

    # Perform ANOVA analysis
    print("\nANOVA Results:")
    for feature in X_train.columns:
        model = ols(f"{feature} ~ y_train", data=pd.concat([X_train, y_train], axis=1)).fit()
        anova_results = anova_lm(model)
        print(f"Feature: {feature}")
        print(anova_results, "\n")


def check_feature_correlation(dataset: Literal['mkd', 'cipi', 'combined'] = 'mkd'):
    feature_dataframe = data_loader_util.get_df(dataset=dataset)

    # Dynamically select all remaining feature columns
    features = feature_dataframe.columns.difference(['mkd_rating', 'henle_rating', 'id', 'title'])

    corr_matrix = feature_dataframe[features].corr()

    # Print correlation matrix
    print("Feature Correlation Matrix:\n", corr_matrix)

    # Plot heatmap
    plt.figure(figsize=(30, 25))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.show()


if __name__ == "__main__":
    # anova(ps_test_ids, use_henle_rating=False, dataset='mkd')
    check_feature_correlation(dataset='mkd')
