"""Original bilingual laboratory phrases; NOT a conversational training corpus.

Templates are grouped by syntax/scenario so holdout families never enter train.
Alternative user-supplied TSVs must contain split, group, es, en, with consent
and compatible provenance supplied to the training command.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class Pair:
    group: str
    split: str
    es: str
    en: str


OBJECTS = [
    ("el registro", "the log"), ("la versión", "the version"),
    ("el servidor", "the server"), ("la copia", "the copy"),
    ("el informe", "the report"), ("el archivo", "the file"),
    ("el tablero", "the dashboard"), ("el paquete", "the package"),
    ("la tarea", "the task"), ("el enlace", "the link"),
    ("la consulta", "the query"), ("el monitor", "the monitor"),
]
TIMES = [
    ("las nueve", "nine"), ("las diez", "ten"), ("las once", "eleven"),
    ("el mediodía", "noon"), ("la reunión", "the meeting"),
    ("el cierre", "closing time"),
]
TEMPLATES = {
    "train": [
        ("request-check", "¿Podés verificar {obj} antes de {when}?", "Can you check {obj} before {when}?"),
        ("no-send", "No envíes {obj} hasta después de {when}.", "Do not send {obj} until after {when}."),
        ("status-open", "Voy a abrir {obj} después de {when}.", "I will open {obj} after {when}."),
        ("review-together", "Revisemos {obj} después de {when}.", "Let's review {obj} after {when}."),
        ("ask-copy", "¿Necesitás {obj} antes de {when}?", "Do you need {obj} before {when}?"),
        ("schedule-share", "Quiero compartir {obj} antes de {when}.", "I want to share {obj} before {when}."),
        ("not-ready", "No voy a terminar {obj} antes de {when}.", "I will not finish {obj} before {when}."),
        ("reminder", "Acordate de revisar {obj} después de {when}.", "Remember to review {obj} after {when}."),
        ("already", "Ya terminé de preparar {obj} antes de {when}.", "I finished preparing {obj} before {when}."),
        ("conditional", "Si falla {obj}, avisame antes de {when}.", "If {obj} fails, let me know before {when}."),
    ],
    "dev": [
        ("dev-ask-ready", "¿Podemos usar {obj} para {when}?", "Can we use {obj} by {when}?"),
        ("dev-send-after", "Después de {when} te envío {obj}.", "After {when} I will send you {obj}."),
    ],
    "test": [
        ("test-before", "Antes de {when} tengo que verificar {obj}.", "Before {when} I have to check {obj}."),
        ("test-negative", "Si no funciona {obj}, esperá hasta después de {when}.", "If {obj} does not work, wait until after {when}."),
        ("test-question", "¿Querés que revisemos {obj} después de {when}?", "Do you want us to review {obj} after {when}?"),
    ],
}


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def generated():
    pairs = []
    for split, templates in TEMPLATES.items():
        for group, es, en in templates:
            for obj_es, obj_en in OBJECTS:
                for when_es, when_en in TIMES:
                    pairs.append(Pair(group, split,
                                      es.format(obj=obj_es, when=when_es),
                                      en.format(obj=obj_en, when=when_en)))
    return pairs


def load_pairs(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return [Pair(row["group"], row["split"], row["es"].strip(), row["en"].strip())
                for row in csv.DictReader(file, delimiter="\t")]


def evaluate_pairs(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return [Pair("prior-benchmark", "benchmark", row["es"].strip(), row["en"].strip())
                for row in csv.DictReader(file, delimiter="\t")]


def validate(pairs, benchmark=()):
    groups, text_sets = {}, {}
    for p in list(pairs) + list(benchmark):
        if p.split not in {"train", "dev", "test", "benchmark"}:
            raise ValueError("Invalid split")
        if not p.group or not p.es or not p.en:
            raise ValueError("Empty group/pair")
        if groups.setdefault(p.group, p.split) != p.split:
            raise ValueError("Group crosses split")
        for lang, text in (("es", p.es), ("en", p.en)):
            normalized = normalize(text)
            if not normalized:
                raise ValueError("Empty normalized text")
            previous = text_sets.setdefault((lang, normalized), p.split)
            if previous != p.split:
                raise ValueError("Normalized sentence crosses split")
    if not all(any(p.split == split for p in pairs) for split in ("train", "dev", "test")):
        raise ValueError("Train, dev and test must be nonempty")


if __name__ == "__main__":
    rows = generated()
    validate(rows)
    print({split: sum(p.split == split for p in rows) for split in ("train", "dev", "test")})
