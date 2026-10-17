"""Text normalisation before G2P: temperatures, dates, fractions, units, phone numbers, version strings, roman numerals,
abbreviated years and thinking fillers. Conservative: anything not recognised is left to the G2P. Pronunciation overrides
[word](/IPA/) and style tags [tag] pass through untouched.
"""
import re

from num2words import num2words

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
UNITS = {  # abbreviation -> (singular, plural); only matched right after a number
    "km/h": ("kilometer per hour", "kilometers per hour"), "mph": ("mile per hour", "miles per hour"),
    "km": ("kilometer", "kilometers"), "cm": ("centimeter", "centimeters"), "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"), "mg": ("milligram", "milligrams"), "g": ("gram", "grams"), "ml": ("milliliter", "milliliters"),
    "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"), "ft": ("foot", "feet"),
    "tbsp": ("tablespoon", "tablespoons"), "tsp": ("teaspoon", "teaspoons"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
    "min": ("minute", "minutes"), "mins": ("minute", "minutes"), "sec": ("second", "seconds"), "secs": ("second", "seconds"),
    "GB": ("gigabyte", "gigabytes"), "MB": ("megabyte", "megabytes"), "TB": ("terabyte", "terabytes"), "kWh": ("kilowatt hour", "kilowatt hours"),
}
FRACTIONS = {(1, 2): "one half", (1, 4): "one quarter", (3, 4): "three quarters"}
ROMAN_CONTEXT = {"chapter", "chapters", "part", "parts", "volume", "volumes", "book", "books", "act", "acts", "scene", "scenes",
                 "section", "sections", "phase", "phases", "type", "class", "war", "level", "season", "episode", "tier", "grade"}
ROMAN_RE = r"(?:X{0,3})(?:IX|IV|V?I{0,3})"
DIGIT = {"0": "oh", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
PROTECT = re.compile(r"\[[^\]]*\]\(/[^/]*/\)|\[[a-z][a-z ]*\]")   # pronunciation overrides and style tags


def _num(x):
    return num2words(float(x)) if "." in x else num2words(int(x))


def _roman(s):
    vals = {"I": 1, "V": 5, "X": 10}
    tot = 0
    for a, b in zip(s, s[1:] + " "):
        tot += -vals[a] if b in vals and vals[b] > vals[a] else vals[a]
    return tot


def _digits(s):
    return " ".join(DIGIT[c] for c in s)


def _unit(m):
    n, u = m[1], m[2]
    sing, plur = UNITS[u]
    return f"{_num(n.replace(',', ''))} {sing if n in ('1', '1.0') else plur}"


def _norm(t):
    # temperatures: -5°C, 350 °F, 20°
    t = re.sub(r"(?<![\w.])(-|−|minus\s)?(\d+(?:\.\d+)?)\s*°\s*([CF])\b",
               lambda m: f"{'minus ' if m[1] else ''}{_num(m[2])} degrees {'Celsius' if m[3] == 'C' else 'Fahrenheit'}", t)
    t = re.sub(r"(?<![\w.])(-|−)?(\d+(?:\.\d+)?)\s*°", lambda m: f"{'minus ' if m[1] else ''}{_num(m[2])} degrees", t)
    # dates: 12/05/2026 (US), 2026-12-05 (ISO)
    t = re.sub(r"\b(1[0-2]|0?[1-9])/(3[01]|[12]\d|0?[1-9])/(\d{4})\b",
               lambda m: f"{MONTHS[int(m[1]) - 1]} {num2words(int(m[2]), to='ordinal')}, {num2words(int(m[3]), to='year')}", t)
    t = re.sub(r"\b(\d{4})-(1[0-2]|0[1-9])-(3[01]|[12]\d|0[1-9])\b",
               lambda m: f"{MONTHS[int(m[2]) - 1]} {num2words(int(m[3]), to='ordinal')}, {num2words(int(m[1]), to='year')}", t)
    # phone numbers: 415-555-0132, (415) 555-0132
    t = re.sub(r"\(?\b(\d{3})\)?[-. ](\d{3})-(\d{4})\b", lambda m: f"{_digits(m[1])}, {_digits(m[2])}, {_digits(m[3])}", t)
    # version strings: 2.0.1, v3.1.4
    t = re.sub(r"\bv?(\d+)\.(\d+)\.(\d+)\b", lambda m: " point ".join(_num(x) if x != "0" else "oh" for x in m.groups()), t)
    # simple fractions (not part of a date or path)
    t = re.sub(r"(?<![\d/])\b([1-9])/([2-9]|1[0-2])\b(?![\d/])",
               lambda m: FRACTIONS.get((int(m[1]), int(m[2])),
                                       f"{num2words(int(m[1]))} {num2words(int(m[2]), to='ordinal')}{'s' if int(m[1]) > 1 else ''}"), t)
    # units right after a number
    units = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
    t = re.sub(rf"(?<![\w.])(\d+(?:[.,]\d+)?)\s?({units})\b(?!\w)", _unit, t)
    # abbreviated years: '09 -> oh nine, '90s -> nineties
    t = re.sub(r"(?<!\w)['’](\d)(\d)s\b", lambda m: num2words(int(m[1] + "0"), to="ordinal").replace("ieth", "ies") if m[2] == "0" else m[0], t)
    t = re.sub(r"(?<!\w)['’](\d)(\d)\b", lambda m: f"{'oh ' + DIGIT[m[2]] if m[1] == '0' else num2words(int(m[1] + m[2]))}", t)
    # thinking fillers: the G2P spells "Hmm" out letter by letter; speak the filler sound instead
    t = re.sub(r"(?<![\w-])([Hh])m{2,}\b", lambda m: "Umm" if m[1] == "H" else "umm", t)
    t = re.sub(r"(?<![\w-])([Hh])mm?(?=[,.!?…]|\s*$)", lambda m: "Umm" if m[1] == "H" else "umm", t)
    # roman numerals: after a context word (chapter IV, World War II), in "IV through VII" chains, and regnal names (Henry VIII)
    def roman_ctx(m):
        return f"{m[1]} {num2words(_roman(m[2]))}"
    t = re.sub(rf"\b((?i:{'|'.join(sorted(ROMAN_CONTEXT))}))\s+({ROMAN_RE})\b(?=[^\w]|$)",
               lambda m: roman_ctx(m) if m[2] and m[2] != "I" or m[1].lower() != "war" and m[2] else m[0], t)
    t = re.sub(rf"(\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
               rf"eighteen|nineteen|twenty|thirty)\b(?:[- ]\w+)?)\s+(through|to|and|or)\s+({ROMAN_RE})\b",
               lambda m: f"{m[1]} {m[2]} {num2words(_roman(m[3]))}" if m[3] else m[0], t)
    t = re.sub(rf"\b([A-Z][a-z]{{2,}})\s+((?:X{{0,3}})(?:IX|IV|V?I{{0,3}}))\b(?![a-z])",
               lambda m: f"{m[1]} the {num2words(_roman(m[2]), to='ordinal')}" if len(m[2]) >= 2 else m[0], t)
    return re.sub(r"\s{2,}", " ", t)


def normalize_for_tts(text):
    """Normalise everything except pronunciation overrides and style tags."""
    out, pos = [], 0
    for m in PROTECT.finditer(text):
        out.append(_norm(text[pos:m.start()])); out.append(m[0]); pos = m.end()
    out.append(_norm(text[pos:]))
    return "".join(out)
