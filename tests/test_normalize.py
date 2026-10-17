from voice1.normalize import normalize_for_tts

TESTS = [
    ("The temperature dropped to -5°C overnight.", "The temperature dropped to minus five degrees Celsius overnight."),
    ("Bake it at 350°F for 25 to 30 minutes.", "Bake it at three hundred and fifty degrees Fahrenheit for 25 to 30 minutes."),
    ("The meeting is at 10:00 on 12/05/2026.", "The meeting is at 10:00 on December fifth, twenty twenty-six."),
    ("We need 3/4 cup of sugar and 2 tbsp of butter.", "We need three quarters cup of sugar and two tablespoons of butter."),
    ("I ran 5 km in 23 minutes and 40 seconds.", "I ran five kilometers in 23 minutes and 40 seconds."),
    ("Call me at 415-555-0132 after 6 pm.", "Call me at four one five, five five five, oh one three two after 6 pm."),
    ("Version 2.0.1 fixes the bug in section 4(b).", "Version two point oh point one fixes the bug in section 4(b)."),
    ("Read chapters IV through VII before Friday.", "Read chapters four through seven before Friday."),
    ("He moved to Chicago in '09.", "He moved to Chicago in oh nine."),
    ("Henry VIII had six wives; World War II ended in 1945.", "Henry the eighth had six wives; World War two ended in 1945."),
    ("I think I can.", "I think I can."),
    ("I saw [Maya](/ˈmaɪə/) and [laughs] 5 km away.", "I saw [Maya](/ˈmaɪə/) and [laughs] five kilometers away."),
    ("It's 1/2 off and 2/3 done.", "It's one half off and two thirds done."),
    ("Hmm, I'm not totally sure.", "Umm, I'm not totally sure."),
    ("Hmmm... let me think. Hm.", "Umm... let me think. Umm."),
    ("Mm-hmm, sure.", "Mm-hmm, sure."),
]


def test_normalize():
    for i, o in TESTS:
        assert normalize_for_tts(i) == o, (i, normalize_for_tts(i), o)
