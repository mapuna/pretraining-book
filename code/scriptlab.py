"""Rebuild or check the script probes. No network requests."""
from pathlib import Path
import csv
import sys
import subprocess
import unicodedata as ud
import regex

ROOT = Path(__file__).resolve().parents[1]
REVS = {
    "Qwen--Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "BAAI--bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "openai--whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1",
}
# Each row is an independent probe. The rows are not translations.
PROBES = [
    ("zh", "Han (simplified)", "图书馆", "Sans CJK SC"),
    ("zt", "Han (traditional)", "圖書館", "Sans CJK TC"),
    ("jp", "Japanese", "取り扱い", "Sans CJK JP"),
    ("kana", "Halfwidth kana", "ｶﾞ", "Sans CJK JP"),
    ("kr", "Korean", "한국어", "Sans CJK KR"),
    ("jamo", "Korean NFD", ud.normalize("NFD","한국어"), "Sans CJK KR"),
    ("hw", "Fullwidth", "Ａ１", "Sans CJK JP"),
    ("hi", "Hindi", "किताब", "Sans Devanagari"),
    ("hn", "Nukta letter", "\u0958", "Sans Devanagari"),
    ("hd", "Nukta pair", "\u0915\u093c", "Sans Devanagari"),
    ("sa", "Sanskrit", "संस्कृतम्", "Sans Devanagari"),
    ("bn", "Bengali", "বাংলা", "Sans Bengali"),
    ("as", "Assamese", "অসমীয়া", "Sans Bengali"),
    ("pa", "Punjabi", "ਪੰਜਾਬੀ", "Sans Gurmukhi"),
    ("gu", "Gujarati", "ગુજરાતી", "Sans Gujarati"),
    ("or", "Odia", "ଓଡ଼ିଆ", "Sans Oriya"),
    ("ta", "Tamil", "தமிழ்", "Sans Tamil"),
    ("ml", "Malayalam", "മലയാളം", "Sans Malayalam"),
    ("kn", "Kannada", "ಕನ್ನಡ", "Sans Kannada"),
    ("te", "Telugu", "తెలుగు", "Sans Telugu"),
    ("ur", "Urdu", "کتاب", "Naskh Arabic"),
    ("eg", "Two signs", "𓀀𓁐", "Sans Egyptian Hieroglyphs"),
    ("eh", "Horizontal", "𓀀\U00013431𓁐", "Sans Egyptian Hieroglyphs"),
    ("ev", "Vertical", "𓀀\U00013430𓁐", "Sans Egyptian Hieroglyphs"),
]

def units(s):
    return len(s.encode()), len(s), len(regex.findall(r"\X", s))

def classify(s, restored):
    if restored == s:
        return "E"
    for form, code in [("NFC", "C"), ("NFKC", "K")]:
        if ud.normalize(form, restored) == ud.normalize(form, s):
            return code
    return "X"

def byte_map():
    direct = [b for b in range(256) if 33 <= b <= 126 or
              161 <= b <= 172 or 174 <= b <= 255]
    extra = [b for b in range(256) if b not in direct]
    return {**{chr(b): b for b in direct},
            **{chr(256+i): b for i, b in enumerate(extra)}}

def audit(tokenizer, s, bytewise):
    r = tokenizer.encode(s, add_special_tokens=False)
    restored = tokenizer.decode(r.ids, skip_special_tokens=False)
    cuts = []
    if bytewise:
        m = byte_map()
        parts = [bytes(m[c] for c in piece) for piece in r.tokens]
        assert b"".join(parts) == restored.encode()
        end = 0
        for p in parts[:-1]:
            end += len(p)
            if restored.encode()[end] & 0xc0 == 0x80:
                cuts.append(end)
    return [len(r.ids), classify(s, restored), restored,
            " ".join(map(str, r.ids)), " ".join(map(str, cuts))]

def probe(cache):
    from tokenizers import Tokenizer
    models = [Tokenizer.from_file(str(cache / ("models--"+m) /
              "snapshots" / rev / "tokenizer.json"))
              for m, rev in REVS.items()]
    for key, label, s, _ in PROBES:
        row = [key, label, s, *units(s)]
        for i, model in enumerate(models):
            row += audit(model, s, i != 1)
        yield list(map(str, row))

def check(rows):
    assert len(rows) == len(PROBES)
    for row, (key, label, s, _) in zip(rows, PROBES):
        assert row[:6] == [key, label, s, *map(str, units(s))]
        for j in (6, 11, 16):
            size, flag, decoded, ids, cuts = row[j:j+5]
            assert len(ids.split()) == int(size)
            assert flag == classify(s, decoded)
            for cut in cuts.split():
                assert decoded.encode()[int(cut)] & 0xc0 == 0x80
    assert rows[-1][14] == rows[-2][14] == rows[-3][14]
    assert rows[4][9] == rows[5][9]
    assert rows[8][9] == rows[9][9]

def typeset(rows):
    lines = []
    def shape(key, s, font):
        subprocess.run(["pango-view", "-q", "--pixels", "--margin=0",
                        "--font=Noto "+font+" 18", "--text="+s,
                        "-o", str(ROOT/"glyphs"/(key+".pdf"))], check=True)
    shape("aone", "𓀀", "Sans Egyptian Hieroglyphs")
    shape("bone", "𓁐", "Sans Egyptian Hieroglyphs")
    for row, (_, _, s, font) in zip(rows, PROBES):
        key, label = row[:2]
        if key not in {"eh", "ev"}:
            shape(key, s, font)
        cells = [label, r"\sampleglyph{"+key+"}", *row[3:6]]
        cells += [row[j]+r"\,"+row[j+1] for j in (6,11,16)]
        cells.append(str(len(row[10].split())))
        lines.append(" & ".join(cells)+r" \\")
    for name, table in [("east",lines[:7]), ("south",lines[7:21]),
                        ("sign",lines[21:])]:
        (ROOT/"chapters"/(name+"rows.tex")).write_text(
            "\n".join(table)+"\n", encoding="utf-8")

if __name__ == "__main__":
    out = ROOT/"code"/"probes.csv"
    fields = ["key", "label", "source", "bytes", "scalars", "clusters"]
    fields += [p+"_"+f for p in ("q","b","w")
               for f in ("n","flag","decoded","ids","cuts")]
    if "--measure" in sys.argv:
        cache = Path(sys.argv[sys.argv.index("--measure")+1]).expanduser()
        rows = list(probe(cache))
        check(rows)
        with out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerows([fields, *rows])
    with out.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    assert header == fields
    check(rows)
    if "--render" in sys.argv:
        typeset(rows)
    print("Checked", len(rows), "rows with Unicode", ud.unidata_version,
          "and regex", regex.__version__)
