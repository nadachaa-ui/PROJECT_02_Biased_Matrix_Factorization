"""Plot helpers shared by scripts."""
import matplotlib.pyplot as plt


def bar_comparison(table, column, path, title=""):
    """Save a bar chart of table[column] (a dataframe indexed by model name) to path."""
    ax = table[column].plot.barh(figsize=(8, 4), title=title)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
