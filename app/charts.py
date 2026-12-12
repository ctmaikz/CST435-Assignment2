"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Word Frequency Visualisation

Generate horizontal bar charts for overall,
positive and negative tweet word frequencies.
"""

import csv
import argparse
from pathlib import Path

import matplotlib

# Generate charts without opening interactive windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"

# Available dataset sizes
DATASET_SIZES = (25, 50, 100)

# Chart configuration
CHART_CONFIG = {
    "overall": {
        "title": "Top 20 Overall Words",
        "color": "#3572B0"
    },

    "positive": {
        "title": "Top 20 Words in Positive Tweets",
        "color": "#26966E"
    },

    "negative": {
        "title": "Top 20 Words in Negative Tweets",
        "color": "#D65F5F"
    }
}

# Dataset information
DATASET_RECORDS = {
    25: 400000,
    50: 800000,
    100: 1600000
}

# Global chart appearance
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#374151",
    "xtick.color": "#4B5563",
    "ytick.color": "#374151",
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


def read_results(file_path):

    """
    Read word-frequency results from a CSV file.
    """

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Result file not found: {file_path}"
        )

    results = []

    with file_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        # Validate CSV header
        if reader.fieldnames != ["word", "count"]:
            raise ValueError(
                f"Invalid CSV header in {file_path.name}"
            )

        for row in reader:

            word = row["word"]
            count = int(row["count"])

            if not word or count <= 0:
                raise ValueError(
                    f"Invalid result in {file_path.name}"
                )

            results.append((word, count))

    # Validate number of records
    if len(results) != 20:
        raise ValueError(
            f"Expected 20 words in {file_path.name}, "
            f"found {len(results)}"
        )

    # Check for duplicate words
    if len({word for word, count in results}) != 20:
        raise ValueError(
            f"Duplicate words in {file_path.name}"
        )

    # Sort by frequency and alphabetical order
    results.sort(
        key=lambda item: (-item[1], item[0])
    )

    return results


def draw_bar_chart(
    ax,
    results,
    title,
    color,
    combined=False,
    max_frequency=None
):

    """
    Draw a horizontal word-frequency bar chart.
    """

    words = [word for word, count in results]

    frequencies = [
        count for word, count in results
    ]

    # Create horizontal bars
    bars = ax.barh(
        words,
        frequencies,
        color=color,
        height=0.65,
        edgecolor="none"
    )

    # Display highest frequency at the top
    ax.invert_yaxis()

    # Axis title
    ax.set_title(
        title,
        fontsize=13 if combined else 17,
        color="#1F2937",
        pad=18
    )

    ax.set_xlabel(
        "Word Frequency",
        fontsize=10 if combined else 12,
        labelpad=10
    )

    # Format numerical values
    ax.xaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    # Light vertical gridlines
    ax.set_axisbelow(True)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.35,
        color="#9CA3AF"
    )

    # Remove unnecessary borders
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Adjust tick appearance
    ax.tick_params(
        axis="y",
        length=0,
        labelsize=10 if combined else 11
    )

    ax.tick_params(
        axis="x",
        length=0,
        labelsize=8 if combined else 10
    )

    # Set chart limits
    maximum = (
        max_frequency
        if max_frequency is not None
        else max(frequencies)
    )

    ax.set_xlim(
        0,
        maximum * (1.30 if combined else 1.20)
    )

    if combined:
        ax.locator_params(axis="x", nbins=4)

    # Display frequency beside each bar
    for bar, frequency in zip(bars, frequencies):

        ax.text(
            bar.get_width() + maximum * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{frequency:,}",
            va="center",
            ha="left",
            fontsize=8 if combined else 10,
            color="#374151"
        )


def create_individual_chart(
    results,
    category,
    size,
    output_folder,
    source
):

    """
    Generate an individual word-frequency chart.
    """

    config = CHART_CONFIG[category]

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    draw_bar_chart(
        ax,
        results,
        config["title"],
        config["color"]
    )

    # Dataset description
    fig.text(
        0.5,
        0.025,
        (
            f"Sentiment140 | {size}% Dataset | "
            f"{DATASET_RECORDS[size]:,} Tweets | "
            f"{source}"
        ),
        ha="center",
        fontsize=10,
        color="#6B7280"
    )

    fig.tight_layout(
        rect=[0.02, 0.06, 0.98, 0.98]
    )

    # Output filename
    output_file = (
        output_folder
        / f"top20_{category}_{size}.png"
    )

    # Save high-resolution image
    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Generated: {output_file.name}")


def create_combined_chart(
    all_results,
    size,
    output_folder,
    source
):

    """
    Generate a combined three-panel chart.
    """

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 9)
    )

    # Use the same frequency scale across panels
    maximum = max(
        count
        for results in all_results.values()
        for word, count in results
    )

    for ax, category in zip(
        axes,
        CHART_CONFIG
    ):

        config = CHART_CONFIG[category]

        draw_bar_chart(
            ax,
            all_results[category],
            config["title"],
            config["color"],
            combined=True,
            max_frequency=maximum
        )

    # Main figure title
    fig.suptitle(
        "Word-Frequency Analysis of Sentiment140",
        fontsize=22,
        fontweight="bold",
        color="#1F2937",
        y=0.98
    )

    # Subtitle
    fig.text(
        0.5,
        0.925,
        (
            f"{size}% Dataset | "
            f"{DATASET_RECORDS[size]:,} Tweets | "
            f"{source}"
        ),
        ha="center",
        fontsize=13,
        color="#6B7280"
    )

    # Additional explanation
    fig.text(
        0.5,
        0.02,
        (
            "Bars represent word occurrences. "
            "Positive and negative panels use "
            "the original sentiment labels."
        ),
        ha="center",
        fontsize=10,
        color="#6B7280"
    )

    fig.tight_layout(
        rect=[0.01, 0.055, 0.99, 0.90],
        w_pad=3
    )

    output_file = (
        output_folder
        / f"combined_analysis_{size}.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Generated: {output_file.name}")


def generate_charts(size, source_type):

    """
    Generate all charts for one dataset size.
    """

    input_folder = (
        OUTPUT_DIR
        / source_type
        / str(size)
    )

    output_folder = (
        OUTPUT_DIR
        / "visualisations"
        / source_type
        / str(size)
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    if source_type == "reference":
        source = "Sequential Python Reference"
    else:
        source = "Apache Spark Results"

    print("\n" + "=" * 65)
    print(f"GENERATING CHARTS FOR {size}% DATASET")
    print("=" * 65)

    all_results = {}

    # Read all three result files
    for category in CHART_CONFIG:

        input_file = (
            input_folder
            / f"{category}.csv"
        )

        all_results[category] = read_results(
            input_file
        )

    # Generate three individual charts
    for category, results in all_results.items():

        create_individual_chart(
            results,
            category,
            size,
            output_folder,
            source
        )

    # Generate the combined chart
    create_combined_chart(
        all_results,
        size,
        output_folder,
        source
    )

    print(
        f"\nCharts saved to: "
        f"output/visualisations/{source_type}/{size}/"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Generate word-frequency charts."
    )

    parser.add_argument(
        "--source",
        choices=["reference", "spark"],
        default="reference",
        help="Select the result source."
    )

    parser.add_argument(
        "--size",
        type=int,
        choices=[25, 50, 100],
        help="Generate charts for one dataset size."
    )

    args = parser.parse_args()

    print("=" * 65)
    print("SENTIMENT140 WORD-FREQUENCY VISUALISATION")
    print("=" * 65)

    print(f"\nResult source: {args.source}")

    sizes = (
        [args.size]
        if args.size is not None
        else DATASET_SIZES
    )

    for size in sizes:

        generate_charts(
            size,
            args.source
        )

    print("\n" + "=" * 65)
    print("ALL VISUALISATIONS GENERATED SUCCESSFULLY")
    print("=" * 65)

    print(f"Total charts: {len(sizes) * 4}")
    print("Image resolution: 300 DPI")


if __name__ == "__main__":
    main()