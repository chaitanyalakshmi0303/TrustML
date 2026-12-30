"""Read real-world CSV bytes, reporting every adjustment instead of hiding it."""
import csv
import io
import re
import pandas as pd

MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "?"}

def decode(raw, notes):
    if raw.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        raise ValueError("This is an Excel workbook (or zip), not a CSV, even if the name ends in .csv.")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    elif raw[1:200:2].count(0) > len(raw[1:200:2]) * 0.6:
        encodings = ("utf-16-le",)
    else:
        encodings = ("utf-8-sig", "cp1252", "latin1")
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("The file's text encoding could not be read. It may be damaged.")
    bad = [c for c in text if ord(c) < 32 and c not in "\t\r\n"]
    if len(bad) > max(3, len(text) * 0.01):
        raise ValueError("This looks like a binary file, not a text CSV.")
    if bad:
        notes.append(f"Removed {len(bad)} invisible control character(s).")
        text = text.translate({ord(c): None for c in set(bad)})
    if any(127 <= ord(c) < 160 for c in text):
        notes.append("Some characters are unusual for this encoding. Check text columns.")
    return text, encoding

def parse(text, delimiter):
    try:
        return [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
                if any(c.strip() for c in r)]
    except csv.Error as e:
        raise ValueError(f"Malformed CSV: {e}. Check for an unclosed quote.")

def detect_delimiter(text):
    """Pick the delimiter that splits the first lines most consistently."""
    sample = "".join(text.splitlines(True)[:50])
    def score(d):
        rows = [r for r in csv.reader(io.StringIO(sample), delimiter=d) if r]
        width = len(rows[0]) if rows else 0
        return (sum(len(r) == width for r in rows) / len(rows), width) if width > 1 else (0, 0)
    best = max([",", ";", "\t", "|"], key=score)
    return best if score(best)[1] > 1 else ","

def convert(column, delimiter, name, notes):
    """Turn a text column into numbers only if every non-missing value is a number."""
    values = column.str.strip()
    values = values.mask(values.str.lower().isin(MISSING))
    present = values.dropna()
    if present.empty or present.str.match(r"-?0\d").any():  # keep IDs such as 007
        return values
    if delimiter != "," and present.str.fullmatch(r"-?\d+(,\d+)?").all() and present.str.contains(",").any():
        values = values.str.replace(",", ".", regex=False)
        notes.append(f"'{name}': read decimal commas as decimal points.")
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().sum() == len(present):
        return numbers
    if numbers.notna().sum() > len(present) * 0.8:
        notes.append(f"'{name}' is mostly numeric but has text values, so it is treated as text.")
    return values

def read_csv_bytes(raw):
    """Return (dataframe, info). Raise ValueError with a specific reason."""
    notes = []
    text, encoding = decode(raw, notes)
    delimiter = None
    hint = re.match(r"sep=(.)\r?\n", text)  # Excel's optional first line
    if hint:
        delimiter, text = hint.group(1), text[hint.end():]
    delimiter = delimiter or detect_delimiter(text)
    rows = parse(text, delimiter)
    if len(rows) < 2:
        raise ValueError("The file needs a header row and at least one data row.")
    header, data = rows[0], rows[1:]
    width, short = len(header), 0
    for number, row in enumerate(data, start=2):
        if any(c.strip() for c in row[width:]):
            raise ValueError(f"Record {number} has {len(row)} fields but the header has {width}.")
        short += len(row) < width
        row[:] = (row + [""] * width)[:width]
    if short:
        notes.append(f"{short} short row(s): the absent fields are treated as missing.")
    names = []
    for i, name in enumerate(header):
        base = name.strip() or f"column_{i + 1}"
        new, n = base, 2
        while new in names:
            new, n = f"{base}_{n}", n + 1
        if new != name:
            notes.append(f"Column {i + 1} is shown as '{new}'.")
        names.append(new)
    frame = pd.DataFrame(data, columns=names, dtype=str)
    for name in names:
        frame[name] = convert(frame[name], delimiter, name, notes)
    return frame, {"encoding": encoding, "delimiter": delimiter, "notes": notes}
