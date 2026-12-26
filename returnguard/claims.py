"""Conservative review triggers for facts absent from the three order lookups."""

import re
from datetime import date

GIFT = re.compile(
    r"\b(?:gifts?|gifted|gifted to me|(?:a|as a|birthday|wedding|christmas) present|"
    r"gave me|given to me|(?:bought|purchased)(?: \w+){0,5} for me)\b"
)
REPLACEMENT = re.compile(
    r"\b(?:replacements?|replaced|re-?ship(?:ped|ment)?|re-?sent|substitute|swapped|"
    r"second shipment|in place of|sent (?:me )?a new one)\b"
)
DAMAGE = re.compile(
    r"\b(?:damage[ds]?|broken|defect(?:s|ive)?|faulty|crack(?:ed|s)?|chipped|"
    r"shattered|dented|crushed|smashed|scratched|torn|ripped|leak(?:s|ing|ed)?|"
    r"dead on arrival|stopped working|malfunction(?:s|ing|ed)?)\b"
)

ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
DELIVERY = re.compile(
    r"\b(?:delivered|delivery|arrived|arrival|came|received|got|turned up|showed up|dropped off)\b"
)
DATES = re.compile(
    rf"{ISO.pattern}|\b(?:day before yesterday|yesterday|today|this morning|last night|"
    r"(?P<count>(?:twenty|thirty)[ -]\w+|\w+) (?P<unit>days?|weeks?) ago)\b"
)
VAGUE = re.compile(
    r"\b(?:last (?:week|month)|(?:months?|years?|hours?) ago|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|\d{1,2}[/-]\d{1,2})\b"
)
NUMBERS = dict(
    enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
)
COUNTS = {word: number for number, word in NUMBERS.items()} | {"a": 1, "thirty": 30}
RELATIVE = {
    "today": 0,
    "this morning": 0,
    "yesterday": 1,
    "last night": 1,
    "day before yesterday": 2,
}


def elapsed(match, as_of):
    term = match.group()
    if term in RELATIVE:
        return RELATIVE[term]
    if ISO.fullmatch(term):
        return (date.fromisoformat(as_of) - date.fromisoformat(term)).days
    count = match["count"]
    if count.isdecimal():
        number = int(count)
    else:
        number = sum(COUNTS[part] for part in count.replace("-", " ").split())
    return number * (7 if match["unit"].startswith("week") else 1)


def conflict(msg, days, as_of):
    # Keep the original explicit numeric "N days ago" consistency check.
    if any(int(n) != days for n in re.findall(r"\b(\d+) days? ago", msg)):
        return True
    # A request or an opening date is not necessarily the delivery date.
    for clause in re.split(r"[.!?;\n]|\b(?:and|but|then)\b", msg):
        if not DELIVERY.search(clause):
            if ISO.search(clause):
                return True  # Cannot attach this calendar date to a verified event.
            continue
        if VAGUE.search(ISO.sub("", clause)):
            return True
        try:
            if any(elapsed(match, as_of) != days for match in DATES.finditer(clause)):
                return True
        except (ValueError, KeyError):
            return True  # Impossible date or unsupported quantity.
    return False
