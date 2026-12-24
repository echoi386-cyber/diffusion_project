"""The maths must keep giving the numbers it gave before the cleanup."""

import json

import pytest
import reference_cases

EXPECTED = json.loads(reference_cases.REFERENCE_FILE.read_text())


@pytest.fixture(scope="module")
def actual():
    return reference_cases.compute()


def test_same_cases(actual):
    assert actual.keys() == EXPECTED.keys()


@pytest.mark.parametrize("name", EXPECTED)
def test_value_unchanged(actual, name):
    assert actual[name] == pytest.approx(EXPECTED[name], rel=1e-3, abs=1e-5)
