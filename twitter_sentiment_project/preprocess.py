"""Text preprocessing - based on your original preprocess.py (nltk stopwords + regex),
extended for tweets (mentions, hashtags, emoticons, repeated letters, negation-safe stopwords)."""
import re

try:
    import nltk
    try:
        from nltk.corpus import stopwords
        STOP = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        STOP = set(stopwords.words("english"))
except Exception:  # nltk or its data unavailable -> built-in fallback list
    STOP = set("""a an the and or but if while of at by for with about against between into through during
    before after above below to from up down in out on off over under again further then once here there when
    where why how all any both each few more most other some such own same so than too very s can will just
    now i me my myself we our ours you your he him his she her it its they them their what which who whom this
    that these those am is are was were be been being have has had having do does did doing rt via amp""".split())

# negations carry sentiment ("not good"); the default nltk list removes them, so we keep them
STOP -= {"no", "nor", "not", "don", "t", "didn", "doesn", "isn", "wasn", "couldn", "wouldn", "shouldn", "won"}

URL = re.compile(r"https?://\S+|www\.\S+")          # your original: http\S+
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\w+)")
NON_ALPHA = re.compile(r"[^a-z\s]")                 # your original: [^a-zA-Z ]
REPEAT = re.compile(r"(.)\1{2,}")
EMOTICONS = {":)": " happy ", ":-)": " happy ", ":d": " happy ", ";)": " happy ",
             ":(": " sad ", ":-(": " sad ", ":'(": " sad "}


def clean_text(text):
    t = str(text).lower()
    for k, v in EMOTICONS.items():
        t = t.replace(k, v)
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = HASHTAG.sub(r"\1", t)
    t = t.replace("&amp;", " ")
    t = REPEAT.sub(r"\1\1", t)
    t = NON_ALPHA.sub(" ", t)
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 1)
