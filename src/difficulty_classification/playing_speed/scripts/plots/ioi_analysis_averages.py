import matplotlib.pyplot as plt
from src.difficulty_classification.playing_speed.util.data import loader as data_loader_util


def plot_avg_speed_by_henle(df, hand='right', stat='avg', title='Average Playing Speed by Henle Difficulty', output_path='cipi_avg_speed_by_henle.svg'):
    column_name = f"{hand}_{stat}"

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame.")
    if 'henle_rating' not in df.columns:
        raise ValueError("Column 'henle_rating' not found in DataFrame.")

    # Group by Henle difficulty and compute mean playing speed
    grouped = df.groupby('henle_rating')[column_name].mean()
    henle_levels = grouped.index.tolist()
    avg_speeds = grouped.values.tolist()

    plt.figure(figsize=(8, 5))
    plt.bar(henle_levels, avg_speeds, color='skyblue')
    plt.xlabel('Henle Difficulty Level')
    plt.ylabel('Average Notes/sec')
    plt.title(title)
    plt.xticks(henle_levels)
    plt.tight_layout()
    plt.savefig(output_path, format='svg')
    plt.show()


if __name__ == '__main__':
    df = data_loader_util.get_cipi_df()
    plot_avg_speed_by_henle(df, hand='left', stat='95', title='Left Hand 95th Percentile Playing Speeds by Henle Difficulty (CIPI)', output_path='cipi_left_95_speed_by_henle.svg')
