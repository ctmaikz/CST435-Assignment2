"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Spark Dataset Integration

Load prepared Sentiment140 datasets and apply
text preprocessing using PySpark RDD operations.
"""

from preprocessing import tokenize


# Dataset location inside Docker containers
DATASET_DIR = "/opt/spark-data"

# Available dataset sizes
SUPPORTED_SIZES = (25, 50, 100)


def get_dataset_path(size):

    """
    Return the dataset path for the selected percentage.
    """

    if size not in SUPPORTED_SIZES:
        raise ValueError(
            "Dataset size must be 25, 50 or 100."
        )

    return f"{DATASET_DIR}/tweets_{size}.csv"


def load_dataset(spark, size):

    """
    Load the selected CSV dataset into a Spark DataFrame.
    """

    dataset_path = get_dataset_path(size)

    dataframe = (
        spark.read
        .option("header", "true")
        .option("encoding", "UTF-8")
        .option("inferSchema", "false")
        .option("mode", "FAILFAST")
        .option("escape", '"')
        .csv(dataset_path)
    )

    # Validate column names
    expected_columns = ["label", "text"]

    if dataframe.columns != expected_columns:
        raise ValueError(
            f"Unexpected dataset columns: "
            f"{dataframe.columns}"
        )

    return dataframe


def preprocess_record(row):

    """
    Convert a Spark row into a sentiment label
    and a list of cleaned tokens.
    """

    label = row["label"]
    text = row["text"]

    # Validate sentiment label
    if label not in ("0", "4"):
        raise ValueError(
            f"Invalid sentiment label: {label}"
        )

    # Apply shared preprocessing function
    tokens = tokenize(text)

    return label, tokens


def load_tokens(spark, size):

    """
    Load a dataset and apply distributed preprocessing.

    Returns an RDD containing:
    (sentiment_label, list_of_tokens)
    """

    dataframe = load_dataset(spark, size)

    # Convert DataFrame to RDD
    records = dataframe.rdd

    # Apply preprocessing to each record
    tokenized_records = records.map(preprocess_record)

    return tokenized_records