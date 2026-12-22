"""Conservative lexical diagnostics for ES/EN benchmark references.

Not a translation correctness classifier: word order, paraphrases, article/
pronoun ambiguity and numeric formats outside simple integers are limitations.
"""
from __future__ import annotations

from collections import Counter
import unicodedata

import bench_speech as bench


def plain(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


ES = dict(zip("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciseis diecisiete dieciocho diecinueve veinte veintiuno veintidos veintitres veinticuatro veinticinco veintiseis veintisiete veintiocho veintinueve".split(), range(30)))
ES |= dict(zip("treinta cuarenta cincuenta sesenta setenta ochenta noventa".split(), range(30, 100, 10)))
ES |= dict(zip("cien ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos".split(),
               [100, 100, 200, 300, 400, 500, 600, 700, 800, 900]))
EN = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
EN |= dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def normalized_numbers(tokens, language):
    """Normalize simple integers (0–999) without conflating digit sequences."""
    table = ES if language == "es" else EN
    out, i = [], 0
    while i < len(tokens):
        word = plain(tokens[i])
        if word.isdecimal():
            out.append(f"#{int(word)}")
            i += 1
            continue
        if word not in table:
            out.append(tokens[i])
            i += 1
            continue
        n = table[word]
        i += 1
        if language == "en" and 1 <= n <= 9 and i < len(tokens) and tokens[i] == "hundred":
            n *= 100
            i += 1
        if n >= 100:
            j = i + int(language == "en" and i < len(tokens) and tokens[i] == "and")
            v = table.get(plain(tokens[j])) if j < len(tokens) else None
            if v is not None and v < 100:
                n += v
                i = j + 1
        if n % 100 >= 20 and n % 10 == 0:
            j = i + int(language == "es" and i < len(tokens) and tokens[i] == "y")
            v = table.get(plain(tokens[j])) if j < len(tokens) else None
            # ES compounds from thirty upward require 'y'; EN uses no conjunction.
            if v is not None and 1 <= v <= 9 and (language == "en" or j > i):
                n += v
                i = j + 1
        out.append(f"#{n}")
    return out


def numeric_signature(text, lang):
    return [w for w in normalized_numbers(bench.words(text), lang) if w.startswith("#")]


def char_ngram_f1(reference, actual):
    """Mean F1 over 1–6 character n-grams; lexical overlap, not meaning."""
    a = "".join(bench.words(reference))
    b = "".join(bench.words(actual))
    if not a or not b:
        return 0.0
    scores = []
    for n in range(1, min(6, len(a)) + 1):
        ref = Counter(a[i:i+n] for i in range(len(a)-n+1))
        hyp = Counter(b[i:i+n] for i in range(len(b)-n+1))
        common = sum((ref & hyp).values())
        scores.append(2 * common / (sum(ref.values()) + sum(hyp.values())))
    return sum(scores) / len(scores)


def diagnostics(records):
    errors = words = source_number_mismatch = source_number_n = target_number_mismatch = target_number_n = 0
    overlap = []
    for record in records:
        s, r = record["sample"], record["result"]
        ref, heard = (normalized_numbers(bench.words(text), s["source"])
                      for text in (s["text"], r["text"]))
        errors += bench.edits(ref, heard)
        words += len(ref)
        expected, spoken = ([v for v in t if v.startswith("#")] for t in (ref, heard))
        if expected or spoken:
            source_number_n += 1
            source_number_mismatch += expected != spoken
        translation_ref = s.get("reference_translation")
        if translation_ref:
            overlap.append(char_ngram_f1(translation_ref, r["translation"]))
            expected = numeric_signature(translation_ref, s["target"])
            received = numeric_signature(r["translation"], s["target"])
            if expected or received:
                target_number_n += 1
                target_number_mismatch += expected != received
    return {"number_normalized_wer_pct": round(100 * errors / words, 2) if words else None,
            "source_number_warning": {"n": source_number_n, "mismatches": source_number_mismatch},
            "translation_number_warning": {"n": target_number_n, "mismatches": target_number_mismatch},
            "translation_char_ngram_f1": {"n": len(overlap),
                                          "mean": round(sum(overlap) / len(overlap), 4) if overlap else None}}
