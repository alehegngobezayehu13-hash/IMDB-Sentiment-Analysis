
from src.preprocessing import clean_text


def test_lowercase_conversion():
    result = clean_text("THIS MOVIE IS AMAZING")

    assert result == "this movie is amazing"


def test_html_tag_removal():
    result = clean_text("This movie<br />is great")

    assert result == "this movie is great"


def test_punctuation_removal():
    result = clean_text("Amazing!!! Movie???")

    assert result == "amazing movie"


def test_extra_whitespace_removal():
    result = clean_text("This    movie   is    great")

    assert result == "this movie is great"


def test_empty_string():
    result = clean_text("")

    assert result == ""
