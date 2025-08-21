import matplotlib.pyplot as plt

from src.difficulty_classification.playing_speed.util.data import loader as data_loader_util


def plot_speeds_from_df(df, hand='right', stat='avg', title='Playing Speeds', output_path='mkd_playing_speeds.svg'):
    column_name = f"{hand}_{stat}"

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame.")

    speeds = df[column_name]
    x_positions = range(1, len(speeds) + 1)  # X-axis: 1 to 153

    plt.figure(figsize=(10, 6))
    plt.bar(x_positions, speeds, color='skyblue')
    plt.xlabel('Score Index')
    plt.ylabel('Notes/sec')
    plt.title(title)
    plt.xticks(ticks=x_positions[::10], labels=x_positions[::10], rotation=45, ha='right')  # Show every 10th tick
    plt.tight_layout()
    plt.savefig(output_path, format='svg')
    plt.show()


if __name__ == '__main__':
    df = data_loader_util.get_mkd_df()
    plot_speeds_from_df(df, hand='right', stat='avg', title='Right Hand Mean Playing Speeds (MKD)')
