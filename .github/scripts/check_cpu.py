"""Require a one-to-one match between collected Python tests and CPU reports."""

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def check(collection, reports):
    expected = Counter()
    for line in Path(collection).read_text().splitlines():
        path, separator, test = line.partition("::")
        if separator and path.endswith(".py"):
            # JUnit puts classes in classname. Preserve delimiters in parameter IDs.
            base, bracket, params = test.partition("[")
            *classes, name = base.split("::")
            module = path[:-3].replace("/", ".")
            expected[".".join([module, *classes]), name + bracket + params] += 1
    if not expected or max(expected.values()) != 1:
        raise SystemExit("Empty or duplicate CPU collection")
    actual = Counter()
    for report in reports:
        for case in ET.parse(report).iter("testcase"):
            key = case.attrib["classname"], case.attrib["name"]
            if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
                raise SystemExit(f"{report}: unsuccessful CPU test {key}")
            actual[key] += 1
    if expected != actual:
        raise SystemExit(f"Missing: {expected - actual}\nUnexpected or repeated: {actual - expected}")
    print(f"All {len(expected)} collected CPU tests passed exactly once")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2:])
