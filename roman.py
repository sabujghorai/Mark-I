"""Show Hindi / Bengali text in English letters (WhatsApp style). Other scripts are hidden."""
import re
import unicodedata

# Devanagari (U+0900) and Bengali (U+0980) share the same layout, so one table serves both.
CONS = dict(zip(range(0x15, 0x3A), (
    "k kh g gh n ch chh j jh n t th d dh n t th d dh n n p ph b bh m y r r l l l v sh sh s h").split()))
EXTRA = dict(zip("\u0958\u0959\u095a\u095b\u095c\u095d\u095e\u095f\u09dc\u09dd\u09df",
                 "q kh g z r rh f y r rh y".split()))
VOWEL = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ee", 0x09: "u", 0x0A: "oo", 0x0B: "ri",
         0x0D: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x13: "o", 0x14: "au"}
SIGN = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "oo", 0x43: "ri", 0x45: "e",
        0x47: "e", 0x48: "ai", 0x49: "o", 0x4B: "o", 0x4C: "au"}
NUKTA = {"j": "z", "ph": "f", "d": "r", "dh": "rh"}


# common Bengali words whose last "o" is spoken although it is not written
FINAL_O = set("\u0995\u09a4 \u098f\u09a4 \u09af\u09a4 \u09a4\u09a4 \u099b\u09bf\u09b2 \u09b9\u09b2 \u0997\u09c7\u09b2 \u098f\u09b2 "
              "\u09ad\u09be\u09b2 \u09ac\u09a1\u09bc \u099b\u09cb\u099f \u0995\u09cb\u09a8".split())


def _word(m):
    units = []                                   # [consonant, vowel, inherent, tail]
    word = m.group().replace("\u0995\u09cd\u09b7", "\u0995\u09cd\u0996")     # kkh
    word = re.sub("\u09cd\u09af(?!\u09bc)", "\u09cd\u09df", word)          # y-phola -> y
    for ch in word:
        bengali = ch >= "\u0980"
        off = ord(ch) - (0x980 if bengali else 0x900)
        if ch in EXTRA or off in CONS:
            c = EXTRA.get(ch) or CONS[off]
            if bengali:
                c = {"\u099a": "ch", "\u099b": "ch", "\u09af": "j"}.get(ch, c)
            units.append([c, "o" if bengali else "a", True, ""])
        elif off in VOWEL:
            v = "a" if bengali and off == 0x06 else VOWEL[off]
            units.append(["", v, False, ""])
        elif 0x66 <= off <= 0x6F:
            units.append(["", str(off - 0x66), False, ""])
        elif off == 0x4E and bengali:
            units.append(["t", "", False, ""])
        elif units:
            u = units[-1]
            if off in SIGN:
                u[1], u[2] = SIGN[off], False
            elif off == 0x4D:
                u[1], u[2] = "", False
            elif off == 0x3C:
                u[0] = "y" if bengali and u[0] == "j" else NUKTA.get(u[0], u[0])
            elif off in (0x01, 0x02):
                u[3] = "ng" if bengali and off == 0x02 else "n"
            elif off == 0x03:
                u[3] = "h"
    # drop the silent inherent vowel: at the end, then in the middle
    joined = len(units) > 1 and not units[-2][1] and units[-2][0] and units[-1][0] != "y"
    keep = word >= "\u0980" and (joined or word in FINAL_O)
    if len(units) > 1 and units[-1][2] and not units[-1][3] and not keep:
        units[-1][1] = ""
    for i in range(len(units) - 2, 0, -1):
        prev, cur, nxt = units[i - 1], units[i], units[i + 1]
        if cur[2] and not cur[3] and prev[1] and nxt[0] and nxt[1]:
            cur[1] = ""
    if units and units[-1][1] == "a" and units[-1][3] == "n":
        units[-1][1] = "aa"                      # haan, yahaan
    return "".join(c + v + t for c, v, _, t in units)


def romanize(text: str) -> str:
    if text.isascii():
        return text
    text = unicodedata.normalize("NFC", text).replace("\u0964", ".").replace("\u0965", ".")
    text = re.sub(r"[\u0900-\u09ff]+", _word, text)
    # hide anything that is still not English letters or ordinary punctuation
    text = "".join(c for c in text if ord(c) < 0x250 or 0x2000 <= ord(c) < 0x2100)
    return re.sub(r"\s+", " ", text).strip(" ")