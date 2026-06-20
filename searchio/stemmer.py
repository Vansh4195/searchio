"""A compact, pure-Python Porter stemmer.

This is a faithful implementation of the classic Porter (1980) stemming
algorithm. It is deterministic and well-specified, so it can be tested
directly against published reference pairs (e.g. ``running -> run``,
``connection -> connect``, ``caresses -> caress``, ``ponies -> poni``).

No third-party dependencies.

Reference: M.F. Porter, "An algorithm for suffix stripping", 1980.

Author: Vansh Singh
"""

from __future__ import annotations

_VOWELS = frozenset("aeiou")


def _is_consonant(word: str, i: int) -> bool:
    """Return True if the letter at index ``i`` is a consonant.

    'y' is a consonant when preceded by a vowel (or at the start), and a
    vowel otherwise -- the standard Porter treatment.
    """
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        if i == 0:
            return True
        return not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Compute m, the measure of a word/stem.

    m is the number of VC (vowel-then-consonant) sequences. It roughly
    counts syllables and drives the conditions in the later steps.
    """
    count = 0
    i = 0
    n = len(stem)
    # Skip leading consonants.
    while i < n and _is_consonant(stem, i):
        i += 1
    while i < n:
        # Skip the vowel run.
        while i < n and not _is_consonant(stem, i):
            i += 1
        if i >= n:
            break
        # Skip the following consonant run -- that's one VC.
        while i < n and _is_consonant(stem, i):
            i += 1
        count += 1
    return count


def _contains_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(stem: str) -> bool:
    if len(stem) < 2:
        return False
    if stem[-1] != stem[-2]:
        return False
    return _is_consonant(stem, len(stem) - 1)


def _cvc(stem: str) -> bool:
    """Return True if word ends in consonant-vowel-consonant.

    The final consonant must not be w, x, or y. Used by the *o condition.
    """
    if len(stem) < 3:
        return False
    n = len(stem)
    if (
        _is_consonant(stem, n - 3)
        and not _is_consonant(stem, n - 2)
        and _is_consonant(stem, n - 1)
    ):
        return stem[-1] not in "wxy"
    return False


def _ends_with(word: str, suffix: str) -> bool:
    return word.endswith(suffix)


def _replace(word: str, suffix: str, replacement: str) -> str:
    return word[: len(word) - len(suffix)] + replacement


def _step1a(word: str) -> str:
    if word.endswith("sses"):
        return word[:-2]  # sses -> ss
    if word.endswith("ies"):
        return word[:-2]  # ies -> i
    if word.endswith("ss"):
        return word  # ss -> ss
    if word.endswith("s"):
        return word[:-1]  # s -> (drop)
    return word


def _step1b(word: str) -> str:
    if word.endswith("eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            return word[:-1]  # eed -> ee (only when m > 0)
        return word

    flag = False
    if word.endswith("ed"):
        stem = word[:-2]
        if _contains_vowel(stem):
            word = stem
            flag = True
    elif word.endswith("ing"):
        stem = word[:-3]
        if _contains_vowel(stem):
            word = stem
            flag = True

    if flag:
        if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
            return word + "e"
        if _ends_double_consonant(word) and word[-1] not in "lsz":
            return word[:-1]
        if _measure(word) == 1 and _cvc(word):
            return word + "e"
    return word


def _step1c(word: str) -> str:
    # y -> i when the stem before y contains a vowel.
    if word.endswith("y"):
        stem = word[:-1]
        if _contains_vowel(stem):
            return stem + "i"
    return word


# (suffix, replacement) pairs for step 2. Order matters: longest/specific first.
_STEP2 = [
    ("ational", "ate"),
    ("tional", "tion"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("izer", "ize"),
    ("bli", "ble"),
    ("alli", "al"),
    ("entli", "ent"),
    ("eli", "e"),
    ("ousli", "ous"),
    ("ization", "ize"),
    ("ation", "ate"),
    ("ator", "ate"),
    ("alism", "al"),
    ("iveness", "ive"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("aliti", "al"),
    ("iviti", "ive"),
    ("biliti", "ble"),
    ("logi", "log"),
]


def _step2(word: str) -> str:
    for suffix, repl in _STEP2:
        if word.endswith(suffix):
            stem = word[: len(word) - len(suffix)]
            if _measure(stem) > 0:
                return stem + repl
            return word
    return word


_STEP3 = [
    ("icate", "ic"),
    ("ative", ""),
    ("alize", "al"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ful", ""),
    ("ness", ""),
]


def _step3(word: str) -> str:
    for suffix, repl in _STEP3:
        if word.endswith(suffix):
            stem = word[: len(word) - len(suffix)]
            if _measure(stem) > 0:
                return stem + repl
            return word
    return word


_STEP4 = [
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
    "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
]


def _step4(word: str) -> str:
    for suffix in _STEP4:
        if word.endswith(suffix):
            stem = word[: len(word) - len(suffix)]
            if suffix == "ion":
                # 'ion' only removed when stem ends in s or t.
                if _measure(stem) > 1 and stem and stem[-1] in "st":
                    return stem
                return word
            if _measure(stem) > 1:
                return stem
            return word
    return word


def _step5a(word: str) -> str:
    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1:
            return stem
        if m == 1 and not _cvc(stem):
            return stem
    return word


def _step5b(word: str) -> str:
    # Turn -ll into -l when m > 1.
    if _measure(word) > 1 and _ends_double_consonant(word) and word.endswith("l"):
        return word[:-1]
    return word


def stem(word: str) -> str:
    """Return the Porter stem of a single lowercase word.

    Words of length <= 2 are returned unchanged (Porter convention).
    """
    if len(word) <= 2:
        return word
    word = _step1a(word)
    word = _step1b(word)
    word = _step1c(word)
    word = _step2(word)
    word = _step3(word)
    word = _step4(word)
    word = _step5a(word)
    word = _step5b(word)
    return word
