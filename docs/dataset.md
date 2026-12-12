# Sentiment140 Dataset Preparation and Preprocessing

## 1. Overview

This document describes the dataset preparation, validation and
text preprocessing procedures for the CST435 Assignment 2 project,
Distributed Word-Frequency Analysis of Twitter Data Using Apache
Spark and Docker.

Three balanced datasets are prepared to evaluate distributed
processing performance across different input sizes.

## 2. Dataset Source

The project uses the Sentiment140 training dataset hosted by
Stanford University.

- Dataset name: Sentiment140
- Original records: 1,600,000 tweets
- Original file size: 238.80 MB
- Original encoding: Latin-1
- Source: [Sentiment140 Dataset](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip)

### Original Dataset Structure

| Index | Attribute | Description |
|---|---|---|
| 0 | Target | Sentiment label |
| 1 | ID | Tweet identifier |
| 2 | Date | Tweet creation date |
| 3 | Flag | Query information |
| 4 | User | Twitter username |
| 5 | Text | Tweet content |

Only the sentiment label and tweet text are retained for
word-frequency analysis.

### Sentiment Labels

| Label | Sentiment | Number of Tweets |
|---|---|---:|
| 0 | Negative | 800,000 |
| 4 | Positive | 800,000 |
| Total | | 1,600,000 |

## 3. Dataset Preparation

### Download Prepared Datasets

The prepared and verified Sentiment140 datasets are
available through the following shared Google Drive folder.

[Download Prepared Datasets](https://drive.google.com/drive/folders/1YC_kjkCbrJmz1B-IvzArjMJe-WOxNGPL?usp=sharing)

Download the following three files:

- tweets_25.csv
- tweets_50.csv
- tweets_100.csv

Place all three files inside the dataset/ directory
at the project root.

Run the following command to verify dataset integrity:

    python app/verify.py

All three datasets should pass the verification checks.

Group members who download the prepared datasets may
skip Sections 3.1 to 3.3 and proceed directly to
Section 4 (Dataset Verification).

Alternatively, the datasets can be reproduced from
the original source by following Sections 3.1 to 3.3.

### 3.1 Download the Original Dataset

Download the original dataset from the following link.

[Download Sentiment140](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip)

Place the downloaded ZIP file inside the dataset folder at the
project root. Create the folder if it does not exist.

Extract the ZIP file using the following command from the project
root directory.

```cmd
python -m zipfile -e dataset\trainingandtestdata.zip dataset
```

The extracted files are:

- training.1600000.processed.noemoticon.csv
- testdata.manual.2009.06.14.csv

Only the training dataset is used in this project.

### 3.2 Inspect the Original Dataset

Run the following command to inspect the dataset structure,
sentiment distribution and missing values.

```cmd
python app\inspect_dataset.py
```

Expected inspection results:

| Attribute | Value |
|---|---:|
| Total records | 1,600,000 |
| Number of columns | 6 |
| Invalid rows | 0 |
| Empty tweets | 0 |
| Negative tweets | 800,000 |
| Positive tweets | 800,000 |

### 3.3 Generate Balanced Datasets

Run the dataset preparation script.

```cmd
python app\prepare_data.py
```

The preparation process performs the following operations:

1. Validate the original dataset structure.
2. Extract sentiment labels and tweet text.
3. Normalise whitespace.
4. Convert Latin-1 encoding to UTF-8.
5. Apply stratified random sampling.
6. Generate three balanced CSV datasets.
7. Validate the resulting sentiment distributions.

A fixed random seed of 435 is used to support reproducibility.

The samples are nested so that every record in the 25% dataset
is also included in the 50% and 100% datasets.

### 3.4 Generated Datasets

| Filename | Percentage | Negative | Positive | Total | Size |
|---|---:|---:|---:|---:|---:|
| tweets_25.csv | 25% | 200,000 | 200,000 | 400,000 | 30.99 MB |
| tweets_50.csv | 50% | 400,000 | 400,000 | 800,000 | 61.92 MB |
| tweets_100.csv | 100% | 800,000 | 800,000 | 1,600,000 | 123.89 MB |

All generated datasets use UTF-8 encoding and contain two columns.

| Column | Description |
|---|---|
| label | Original sentiment label (0 or 4) |
| text | Tweet content with normalised whitespace |

Example of the prepared CSV format:

```csv
label,text
0,"I am not happy with the traffic today!"
4,"I love studying at USM!"
```

The prepared CSV files retain tweet content for distributed
text preprocessing during Spark execution.

## 4. Dataset Verification

Run the verification script.

```cmd
python app\verify.py
```

The verification script checks:

- CSV column names
- Total record count
- Negative sentiment count
- Positive sentiment count
- Column structure
- Sentiment label validity
- Empty tweet content
- SHA-256 file integrity

Expected verification results:

| Dataset | Records | Validation Status |
|---|---:|---|
| 25% | 400,000 | PASSED |
| 50% | 800,000 | PASSED |
| 100% | 1,600,000 | PASSED |

Upon successful verification, the dataset manifest is generated
at the following location.

```text
docs/manifest.json
```

The manifest contains dataset statistics, sampling information,
file sizes, validation results and SHA-256 checksums.

## 5. Text Preprocessing

The text preprocessing function is implemented in:

```text
app/preprocessing.py
```

The preprocessing pipeline includes:

1. HTML entity decoding.
2. Lowercase conversion.
3. Apostrophe standardisation.
4. URL removal.
5. Twitter mention removal.
6. Tokenization using English alphabetic words.
7. Stop-word removal.

Hashtag words are retained without the hashtag symbol.
Numbers, emojis and most punctuation are excluded.

Negation words such as "not", "no" and "never" are retained.

### Example

Input:

```text
@Sarah I am NOT happy with the traffic today!!!
```

Output:

```python
['not', 'happy', 'traffic', 'today']
```

### Testing the Preprocessing Function

```cmd
python app\preprocessing.py
```

### Importing the Preprocessing Function

```python
from preprocessing import tokenize

tokens = tokenize("I love studying Computer Science!")

print(tokens)
```

Expected output:

```python
['love', 'studying', 'computer', 'science']
```

## 6. Apache Spark Integration

The Spark input helper is implemented in:

```text
app/spark_input.py
```

The helper loads a selected dataset into a Spark DataFrame,
converts the DataFrame into an RDD and applies the shared
preprocessing function to each record.

### 6.1 Docker Volume Mapping

The following paths correspond to the Docker Compose configuration.

| Local Directory | Docker Directory |
|---|---|
| app/ | /opt/spark-apps |
| dataset/ | /opt/spark-data |
| output/ | /opt/spark-output |

### 6.2 Available Dataset Paths

| Dataset | Docker Path |
|---|---|
| 25% | /opt/spark-data/tweets_25.csv |
| 50% | /opt/spark-data/tweets_50.csv |
| 100% | /opt/spark-data/tweets_100.csv |

### 6.3 Loading Tokenized Records

Import the helper function into the main PySpark application.

```python
from spark_input import load_tokens

# Assume an existing SparkSession named spark
records = load_tokens(spark, 25)
```

Supported dataset percentages are 25, 50 and 100.

The function returns an RDD containing sentiment labels and
lists of preprocessed tokens.

Example record structure:

```python
("4", ["love", "studying", "usm"])
("0", ["not", "happy", "traffic"])
```

Sentiment labels are represented as strings.

Tweets with no remaining words after preprocessing return
an empty token list and contribute zero word occurrences.

### 6.4 Python Module Distribution

Include both Python modules when submitting the Spark application.

```text
--py-files /opt/spark-apps/preprocessing.py,/opt/spark-apps/spark_input.py
```

The main Spark application is responsible for creating the
SparkSession, performing MapReduce operations and saving results.

### 6.5 Integration Testing

Before conducting performance experiments, verify that:

- All worker containers can access the input datasets.
- The expected record count is returned for each dataset.
- Both Python modules are available to Spark executors.
- Sufficient input partitions are available for parallel execution.
- Word-frequency results remain consistent across worker configurations.

## 7. Reproducibility

The following measures support reproducible experiments:

- Fixed random seed of 435.
- Balanced sentiment distributions.
- Identical input datasets across worker configurations.
- SHA-256 dataset integrity verification.
- Shared preprocessing implementation.
- Consistent UTF-8 CSV encoding.

Dataset preparation was tested using Python 3.12.10.

The dataset preparation, inspection and verification scripts
require only Python standard libraries.

## 8. Repository File Structure

| File | Description |
|---|---|
| app/inspect_dataset.py | Original dataset inspection |
| app/prepare_data.py | Dataset preparation and sampling |
| app/preprocessing.py | Text cleaning and tokenization |
| app/verify.py | Dataset verification |
| app/spark_input.py | Spark dataset integration |
| docs/manifest.json | Dataset statistics and checksums |
| docs/dataset.md | Dataset documentation |

## 9. Dataset Storage

The original and generated datasets are excluded from Git
through the .gitignore configuration due to their file sizes.

Group members can reproduce the datasets using the preparation
instructions provided in this document.

The same verified dataset files should be used for all performance
experiments to ensure a fair comparison.

## 10. Reference

Stanford University. Sentiment140 Dataset.

https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip
