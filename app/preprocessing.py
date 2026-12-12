"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Dataset and Preprocessing

This module provides text preprocessing functions
for Sentiment140 word-frequency analysis.
"""

import re
import html


# Common English stop words
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if",
    "of", "in", "on", "at", "to", "for", "with",
    "from", "as", "by", "is", "am", "are", "was",
    "were", "be", "been", "being", "i", "me", "my",
    "we", "our", "us", "you", "your", "he", "him",
    "his", "she", "her", "it", "its", "they", "them",
    "their", "this", "that", "these", "those", "do",
    "does", "did", "have", "has", "had", "so",
    "just", "rt", "i'm", "it's", "i've", "i'll",
    "you're", "that's"
}


# Regular expression patterns
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

MENTION_PATTERN = re.compile(r"@\w+")

WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)*")


def tokenize(text):
    """
    Clean a tweet and return a list of meaningful words.
    """

    # Handle empty or missing text
    if not text:
        return []

    # Decode HTML entities
    text = html.unescape(text)

    # Convert text to lowercase
    text = text.lower()

    # Standardise apostrophes
    text = text.replace("’", "'")

    # Remove URLs
    text = URL_PATTERN.sub(" ", text)

    # Remove Twitter mentions
    text = MENTION_PATTERN.sub(" ", text)

    # Extract words and remove punctuation and numbers
    words = WORD_PATTERN.findall(text)

    # Remove stop words
    tokens = [
        word for word in words
        if word not in STOP_WORDS
    ]

    return tokens


# Run sample tests when executed directly
if __name__ == "__main__":

    sample_tweets = [
        "@Sarah I am SO happy today!!! #University https://example.com",
        "I am NOT happy with the traffic today!!!",
        "Visit www.example.com for more information.",
        "I love studying Computer Science at USM!",
        "@John This is the BEST day ever!!!",
        "I love coffee &amp; chocolate.",
        "12345 !!! ???",
        ""
    ]

    print("=" * 60)
    print("SENTIMENT140 TEXT PREPROCESSING TEST")
    print("=" * 60)

    for index, tweet in enumerate(sample_tweets, start=1):

        print(f"\nExample {index}")
        print(f"Original : {tweet}")
        print(f"Tokens   : {tokenize(tweet)}")

    print("\n" + "=" * 60)
    print("Preprocessing test completed.")
    print("=" * 60)