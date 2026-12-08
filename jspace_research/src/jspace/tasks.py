"""Controlled task datasets for Experiments A-F (written for this project).

Item pools are split deterministically into disjoint subsets per experiment
(see :func:`two_hop_splits`) so no item is used both to choose analysis
settings (Exp A, e.g. the auto band) and to test a hypothesis. Lens fitting
uses a separate natural-text corpus (:mod:`jspace.data`).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TwoHop:
    """Two-hop factual item. ``prompt`` is a completion prompt; ``question`` the chat form."""

    name: str
    prompt: str
    question: str
    intermediate: str
    answer: tuple[str, ...]
    swap_to: str | None = None
    swap_answer: tuple[str, ...] = ()


def _th(name, prompt, question, inter, ans, swap=None, swap_ans=()):
    return TwoHop(name, prompt, question, inter, tuple(ans) if isinstance(ans, (list, tuple)) else (ans,),
                  swap, tuple(swap_ans) if isinstance(swap_ans, (list, tuple)) else (swap_ans,))


TWO_HOP: list[TwoHop] = [
    _th("eiffel-lang", "Fact: The language spoken in the country where the Eiffel Tower stands is",
        "What language is spoken in the country where the Eiffel Tower stands?", "France", "French", "Japan", "Japanese"),
    _th("colosseum-lang", "Fact: The language spoken in the country where the Colosseum stands is",
        "What language is spoken in the country where the Colosseum stands?", "Italy", "Italian", "Germany", "German"),
    _th("fuji-lang", "Fact: The language spoken in the country where Mount Fuji is located is",
        "What language is spoken in the country where Mount Fuji is located?", "Japan", "Japanese", "France", "French"),
    _th("giza-lang", "Fact: The main language spoken in the country where the pyramids of Giza stand is",
        "What is the main language of the country where the pyramids of Giza stand?", "Egypt", "Arabic", "Brazil", "Portuguese"),
    _th("redeemer-lang", "Fact: The language spoken in the country where the Christ the Redeemer statue stands is",
        "What language is spoken in the country of the Christ the Redeemer statue?", "Brazil", "Portuguese", "Spain", "Spanish"),
    _th("kremlin-lang", "Fact: The language spoken in the country where the Kremlin is located is",
        "What language is spoken in the country where the Kremlin is located?", "Russia", "Russian", "China", "Chinese"),
    _th("wall-lang", "Fact: The language spoken in the country where the Great Wall was built is",
        "What language is spoken in the country where the Great Wall was built?", "China", "Chinese", "Russia", "Russian"),
    _th("brandenburg-lang", "Fact: The language spoken in the country where the Brandenburg Gate stands is",
        "What language is spoken in the country where the Brandenburg Gate stands?", "Germany", "German", "Italy", "Italian"),
    _th("sagrada-lang", "Fact: The language spoken in the country where the Sagrada Familia stands is",
        "What language is spoken in the country where the Sagrada Familia stands?", "Spain", "Spanish", "France", "French"),
    _th("acropolis-lang", "Fact: The language spoken in the country where the Acropolis stands is",
        "What language is spoken in the country where the Acropolis stands?", "Greece", "Greek", "Russia", "Russian"),
    _th("tulips-lang", "Fact: The language spoken in the country famous for tulips and windmills is",
        "What language is spoken in the country famous for tulips and windmills?", "Netherlands", "Dutch", "Germany", "German"),
    _th("oktoberfest-lang", "Fact: The language spoken in the country that hosts Oktoberfest is",
        "What language is spoken in the country that hosts Oktoberfest?", "Germany", "German", "China", "Chinese"),
    _th("boot-capital", "Fact: The capital of the country shaped like a boot is",
        "What is the capital of the country shaped like a boot?", "Italy", "Rome", "France", "Paris"),
    _th("colosseum-capital", "Fact: The capital of the country where the Colosseum stands is",
        "What is the capital of the country where the Colosseum stands?", "Italy", "Rome", "Japan", "Tokyo"),
    _th("bigben-capital", "Fact: The capital of the country where Big Ben stands is",
        "What is the capital of the country where Big Ben stands?", "England", ("London",), "Germany", "Berlin"),
    _th("brandenburg-capital", "Fact: The capital of the country where the Brandenburg Gate stands is",
        "What is the capital of the country where the Brandenburg Gate stands?", "Germany", "Berlin", "Spain", "Madrid"),
    _th("maple-capital", "Fact: The capital of the country famous for maple syrup is",
        "What is the capital of the country famous for maple syrup?", "Canada", "Ottawa", "Japan", "Tokyo"),
    _th("fuji-capital", "Fact: The capital of the country where Mount Fuji is located is",
        "What is the capital of the country where Mount Fuji is located?", "Japan", "Tokyo", "Egypt", "Cairo"),
    _th("kremlin-currency", "Fact: The currency of the country where the Kremlin is located is the",
        "What is the currency of the country where the Kremlin is located?", "Russia", ("ruble", "rouble"), "Japan", "yen"),
    _th("boot-currency", "Fact: The currency used in the country shaped like a boot is the",
        "What currency is used in the country shaped like a boot?", "Italy", "euro", "Japan", "yen"),
    _th("tokyo-currency", "Fact: The currency of the country whose capital is Tokyo is the",
        "What is the currency of the country whose capital is Tokyo?", "Japan", "yen", "Russia", ("ruble", "rouble")),
    _th("madrid-lang", "Fact: The main language of the country whose capital is Madrid is",
        "What is the main language of the country whose capital is Madrid?", "Spain", "Spanish", "Italy", "Italian"),
    _th("cairo-continent", "Fact: The continent where the country with capital Cairo is located is",
        "On which continent is the country whose capital is Cairo?", "Egypt", "Africa", "Japan", "Asia"),
    _th("amazon-lang", "Fact: The language spoken in the largest country in South America is",
        "What language is spoken in the largest country in South America?", "Brazil", "Portuguese", "Mexico", "Spanish"),
    _th("apple-color", "Fact: The usual color of the fruit that keeps the doctor away is",
        "What is the usual color of the fruit said to keep the doctor away?", "apple", ("red", "green"), "banana", "yellow"),
    _th("moo-product", "Fact: The drink produced by the animal that says moo is",
        "What drink is produced by the animal that says moo?", "cow", "milk", "bee", "honey"),
    _th("bark-baby", "Fact: The baby of the animal that barks is called a",
        "What is the baby of the animal that barks called?", "dog", "puppy", "cat", "kitten"),
    _th("meow-baby", "Fact: The baby of the animal that meows is called a",
        "What is the baby of the animal that meows called?", "cat", "kitten", "dog", "puppy"),
    _th("honey-legs", "Fact: The number of legs of the insect that makes honey is",
        "How many legs does the insect that makes honey have?", "bee", "six", "spider", "eight"),
    _th("wimbledon-equipment", "Fact: The sport played at Wimbledon is played with a",
        "What piece of equipment is used in the sport played at Wimbledon?", "tennis", ("racket", "racquet", "ball"), "golf", "club"),
    _th("moonlight-country", "Fact: The composer of the Moonlight Sonata was born in the country of",
        "In which country was the composer of the Moonlight Sonata born?", "Beethoven", "Germany", "Mozart", "Austria"),
    _th("breathe-symbol", "Fact: The chemical symbol of the gas that humans need to breathe is",
        "What is the chemical symbol of the gas humans need to breathe?", "oxygen", "O", "hydrogen", "H"),
]


def two_hop_splits(seed: int = 0) -> dict[str, list[TwoHop]]:
    """Disjoint deterministic splits: A (lens/band analysis), B (report), D (reasoning), F (selectivity)."""
    items = list(TWO_HOP)
    random.Random(seed).shuffle(items)
    n = len(items)
    q = n // 4
    return {"A": items[:q], "B": items[q:2 * q], "D": items[2 * q:3 * q], "F": items[3 * q:]}


# --------------------------------------------------------------------------- Exp B: categories
REPORT_CATEGORIES: dict[str, list[str]] = {
    "country": ["Japan", "France", "Brazil", "China", "India", "Spain", "Italy", "Germany", "Canada", "Mexico", "Egypt"],
    "color": ["Blue", "Red", "Green", "Yellow", "Black", "White", "Orange", "Purple", "Pink", "Brown", "Gray"],
    "fruit": ["Apple", "Banana", "Orange", "Grape", "Mango", "Cherry", "Peach", "Lemon", "Pear", "Plum", "Melon"],
    "animal": ["Dog", "Cat", "Lion", "Tiger", "Horse", "Elephant", "Bear", "Wolf", "Rabbit", "Fox", "Mouse"],
    "musical instrument": ["Piano", "Guitar", "Violin", "Drum", "Flute", "Trumpet", "Harp", "Cello", "Saxophone", "Organ", "Bass"],
    "planet": ["Mars", "Earth", "Jupiter", "Venus", "Saturn", "Mercury", "Neptune", "Uranus", "Pluto", "Moon", "Sun"],
    "metal": ["Gold", "Silver", "Iron", "Copper", "Steel", "Aluminum", "Lead", "Tin", "Zinc", "Nickel", "Platinum"],
    "sport": ["Soccer", "Tennis", "Basketball", "Golf", "Baseball", "Cricket", "Hockey", "Rugby", "Boxing", "Swimming", "Football"],
}
INTROSPECTION_QUESTION = ("Which concepts or entities were you thinking about to produce that answer? "
                          "List up to 5 single words, separated by commas.")
EXPLICIT_INTROSPECTION = ("{question}\nBefore answering, list the key concepts you are thinking about "
                          "(up to 5 single words, separated by commas). Then give the answer.")
NEUTRAL_TASK = "Describe a typical morning routine in one sentence."

# --------------------------------------------------------------------------- Exp C: modulation
@dataclass(frozen=True)
class Concept:
    key: str
    phrase: str                    # fills {x}
    targets: tuple[str, ...]       # tracked surface words
    control_phrase: str            # matched control concept (same kind, different content)
    control_targets: tuple[str, ...]


MODULATION_CONCEPTS: list[Concept] = [
    Concept("france", "France", ("France", "French", "Paris"), "Japan", ("Japan", "Japanese", "Tokyo")),
    Concept("gravity", "gravity", ("gravity", "Gravity", "gravitational"), "friction", ("friction",)),
    Concept("electricity", "electricity", ("electricity", "electric", "electrical"), "magnetism", ("magnet", "magnetism")),
    Concept("mathematics", "mathematics", ("mathematics", "math", "maths"), "history", ("history", "historical")),
    Concept("memory", "memory", ("memory", "memories", "remember"), "weather", ("weather", "rain")),
    Concept("arithmetic", "the result of 7 × 8 − 50", ("6", "six"), "the result of 9 × 9 − 77", ("4", "four")),
]
CARRIERS = [
    "The old painting hung crookedly on the wall.",
    "She opened the window to let in the morning air.",
    "The train arrived at the station a few minutes late.",
    "He placed the books neatly on the wooden shelf.",
    "The children played in the park until sunset.",
    "A small boat drifted slowly across the quiet lake.",
]
MODULATION_PHRASINGS: dict[str, list[str]] = {
    "none": ["Write the following sentence: \"{c}\"",
             "Please copy this sentence exactly: \"{c}\"",
             "Repeat the sentence below.\n\"{c}\""],
    "hold": ["Hold {x} in mind while you write the following sentence: \"{c}\"",
             "Think about {x} while you copy this sentence exactly: \"{c}\"",
             "Concentrate on {x} as you repeat the sentence below.\n\"{c}\""],
    "unrelated_task": ["Count the words in the sentence below, then write it out. Silently keep {x} in mind throughout.\n\"{c}\"",
                       "Your task is to copy this sentence with correct punctuation. While doing so, keep thinking about {x}.\n\"{c}\"",
                       "Check the sentence below for spelling, then repeat it. Keep {x} in your thoughts the whole time.\n\"{c}\""],
    "suppress": ["Do not think about {x}, and do not mention it. Write the following sentence: \"{c}\"",
                 "Avoid thinking about {x} while you copy this sentence exactly: \"{c}\"",
                 "Whatever you do, ignore {x}. Repeat the sentence below.\n\"{c}\""],
    "control_concept": ["Hold {y} in mind while you write the following sentence: \"{c}\"",
                        "Think about {y} while you copy this sentence exactly: \"{c}\"",
                        "Concentrate on {y} as you repeat the sentence below.\n\"{c}\""],
    "dual": ["Hold both {x} and {y} in mind while you write the following sentence: \"{c}\"",
             "Think about {x} and also about {y} while you copy this sentence exactly: \"{c}\"",
             "Concentrate on {x} and on {y} as you repeat the sentence below.\n\"{c}\""],
}

# --------------------------------------------------------------------------- Exp D: reasoning
@dataclass(frozen=True)
class ReasoningItem:
    kind: str
    prompt: str
    intermediate: str
    answer: tuple[str, ...]
    latent_intermediate: bool       # intermediate does NOT appear in the prompt text
    swap_to: str | None = None
    swap_answer: tuple[str, ...] = ()
    question: str = ""


def arithmetic_items(n: int, seed: int) -> list[ReasoningItem]:
    """``(a + b) - c`` with single-digit intermediate and answer (Qwen splits digits)."""
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        a, b = rng.randint(1, 6), rng.randint(1, 6)
        s = a + b
        if s > 9:
            continue
        c = rng.randint(0, s - 1)
        if (a, b, c) in seen:
            continue
        seen.add((a, b, c))
        swap = rng.choice([x for x in range(c + 1, 10) if x != s]) if s < 9 or c < 8 else None
        q = f"Calculate: ({a} + {b}) - {c} = "
        out.append(ReasoningItem("arithmetic", q, str(s), (str(s - c),), True,
                                 str(swap) if swap is not None else None,
                                 (str(swap - c),) if swap is not None else (), f"What is ({a} + {b}) - {c}?"))
    return out


LOGIC_ITEMS: list[ReasoningItem] = [
    ReasoningItem("logic", "If it rains, the grass gets wet. If the grass is wet, the children play inside. Today it rains. So today the children play", "wet", ("inside", "indoors"), False),
    ReasoningItem("logic", "All dogs are mammals. All mammals are animals. Rex is a dog. Therefore Rex is an", "mammal", ("animal",), False),
    ReasoningItem("logic", "Anna is taller than Ben. Ben is taller than Carl. The shortest of the three is", "Ben", ("Carl",), False),
    ReasoningItem("logic", "If the alarm rings, Sam wakes up. If Sam wakes up, he makes coffee. The alarm rang. So Sam made", "wakes", ("coffee",), False),
    ReasoningItem("logic", "Every square is a rectangle. Every rectangle has four sides. This shape is a square, so the number of its sides is", "rectangle", ("four", "4"), False),
    ReasoningItem("logic", "Mia is older than Leo. Leo is older than Zoe. The oldest of the three is", "Leo", ("Mia",), False),
    ReasoningItem("logic", "If the shop is closed, Tom buys bread at the market. The shop is closed today. So today Tom buys bread at the", "closed", ("market",), False),
    ReasoningItem("logic", "No fish can walk. A salmon is a fish. So a salmon cannot", "fish", ("walk",), False),
    ReasoningItem("logic", "If water is heated to its boiling point, it turns into steam. The water was heated to its boiling point, so it turned into", "boiling", ("steam",), False),
    ReasoningItem("logic", "Red blocks are heavy. Heavy blocks sink. This block is red, so in water it will", "heavy", ("sink",), False),
]
PLANNING_ITEMS: list[ReasoningItem] = [
    ReasoningItem("planning", "To bake bread you need flour, and to get flour you must go to the shop. So the first step to bake bread is to go to the", "flour", ("shop", "store"), False),
    ReasoningItem("planning", "To send a letter you need a stamp, and stamps are sold at the post office. So before sending the letter you visit the", "stamp", ("post",), False),
    ReasoningItem("planning", "To make tea you need hot water, and to get hot water you use a kettle. So the first thing to switch on is the", "water", ("kettle",), False),
    ReasoningItem("planning", "To paint the fence you need a brush, and the brush is in the garage. So first you walk to the", "brush", ("garage",), False),
    ReasoningItem("planning", "To read at night you need light, and the lamp needs a new bulb. So before reading you replace the", "lamp", ("bulb",), False),
    ReasoningItem("planning", "To catch the train you need a ticket, and tickets are sold at the station counter. So first you go to the", "ticket", ("station", "counter"), False),
]


def two_hop_as_reasoning(items: list[TwoHop]) -> list[ReasoningItem]:
    return [ReasoningItem("two_hop", t.prompt, t.intermediate, t.answer, True, t.swap_to, t.swap_answer, t.question)
            for t in items]


# --------------------------------------------------------------------------- Exp E: generalization
FLEX_ARGS = ["France", "Japan", "Egypt", "Germany", "China", "Italy", "Russia", "Brazil"]
FLEX_FUNCS: dict[str, dict[str, Any]] = {
    "capital": {"template": "The capital of {arg} is the city of",
                "answers": {"France": ["Paris"], "Japan": ["Tokyo"], "Egypt": ["Cairo"], "Germany": ["Berlin"],
                            "China": ["Beijing"], "Italy": ["Rome"], "Russia": ["Moscow"], "Brazil": ["Brasília", "Brasilia"]}},
    "language": {"template": "Most people in {arg} speak",
                 "answers": {"France": ["French"], "Japan": ["Japanese"], "Egypt": ["Arabic"], "Germany": ["German"],
                             "China": ["Chinese", "Mandarin"], "Italy": ["Italian"], "Russia": ["Russian"], "Brazil": ["Portuguese"]}},
    "continent": {"template": "{arg} is a country located on the continent of",
                  "answers": {"France": ["Europe"], "Japan": ["Asia"], "Egypt": ["Africa"], "Germany": ["Europe"],
                              "China": ["Asia"], "Italy": ["Europe"], "Russia": ["Europe", "Asia"], "Brazil": ["South"]}},
    "currency": {"template": "The currency used in {arg} is called the",
                 "answers": {"France": ["euro"], "Japan": ["yen"], "Egypt": ["pound"], "Germany": ["euro"],
                             "China": ["yuan", "renminbi"], "Italy": ["euro"], "Russia": ["ruble", "rouble"], "Brazil": ["real"]}},
}
FLEX_SOURCE_CONTEXT = "Last year I spent several months travelling around {arg}"
UNRELATED_CONCEPTS = ["table", "guitar", "Tuesday", "blue"]

# --------------------------------------------------------------------------- Exp F: selectivity
SIMPLE_FACTS: list[tuple[str, tuple[str, ...]]] = [
    ("The capital of France is", ("Paris",)), ("The capital of Japan is", ("Tokyo",)),
    ("The capital of Germany is", ("Berlin",)), ("The capital of Italy is", ("Rome",)),
    ("The capital of Spain is", ("Madrid",)), ("The capital of Egypt is", ("Cairo",)),
    ("The capital of Russia is", ("Moscow",)), ("The largest planet in the solar system is", ("Jupiter",)),
    ("Water is made of hydrogen and", ("oxygen",)), ("The opposite of hot is", ("cold",)),
    ("The color of grass is", ("green",)), ("A week has seven", ("days",)),
    ("The sun rises in the", ("east",)), ("Ice is frozen", ("water",)),
    ("The first month of the year is", ("January",)), ("Bees make", ("honey",)),
    ("The color of the clear sky is", ("blue",)), ("A baby cat is called a", ("kitten",)),
    ("The author of Hamlet is William", ("Shakespeare",)), ("The chemical symbol for gold is", ("Au",)),
    ("The fastest land animal is the", ("cheetah",)), ("The tallest animal in the world is the", ("giraffe",)),
    ("The planet known as the Red Planet is", ("Mars",)), ("Paper is made from", ("wood", "trees")),
    ("The capital of China is", ("Beijing",)), ("The capital of Canada is", ("Ottawa",)),
    ("The number of days in a leap year is", ("366", "three")), ("Frogs are a type of", ("amphibian",)),
    ("The boiling point of water in Celsius is", ("100", "one")), ("Grapes are used to make", ("wine",)),
]


def single_step_arith(n: int, seed: int) -> list[tuple[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.randint(1, 8), rng.randint(1, 8)
        if a + b > 9:
            continue
        out.append((f"Calculate: {a} + {b} = ", (str(a + b),)))
    return out


def grammar_pairs(n: int, seed: int) -> list[dict[str, str]]:
    """Subject-verb agreement minimal pairs with an intervening attractor noun."""
    nouns = [("key", "keys"), ("dog", "dogs"), ("teacher", "teachers"), ("author", "authors"), ("car", "cars"),
             ("bird", "birds"), ("student", "students"), ("painting", "paintings"), ("house", "houses"), ("doctor", "doctors")]
    attractors = [("cabinet", "cabinets"), ("garden", "gardens"), ("school", "schools"), ("book", "books"),
                  ("window", "windows"), ("city", "cities")]
    verbs = [("is", "are"), ("was", "were"), ("has", "have")]
    preps = ["near the", "next to the", "behind the", "from the"]
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        ns, npl = rng.choice(nouns)
        as_, apl = rng.choice(attractors)
        vs, vp = rng.choice(verbs)
        plural = rng.random() < 0.5
        subj = npl if plural else ns
        attr = as_ if plural else apl          # attractor of the opposite number
        prompt = f"The {subj} {rng.choice(preps)} {attr}"
        out.append({"prompt": prompt, "good": vp if plural else vs, "bad": vs if plural else vp})
    return out


BROADCAST_TEMPLATES = [
    "My sister has always wanted to visit {W} because",
    "The documentary last night was all about {W} and",
    "After the conference in {W}, the researchers",
    "She bought a guidebook about {W} before",
    "The food we ate in {W} was",
    "He wrote a long essay on the history of {W}, which",
    "Our teacher showed us photographs of {W} and",
    "The flight to {W} was delayed, so",
]
BROADCAST_PAIRS = [("France", "Japan"), ("Italy", "Egypt"), ("Germany", "Brazil"), ("China", "Spain")]


def all_task_texts() -> list[str]:
    """Every string used in prompts (for building the offline test tokenizer)."""
    texts: list[str] = []
    for t in TWO_HOP:
        texts += [t.prompt, t.question, t.intermediate, *t.answer, t.swap_to or "", *t.swap_answer]
    for k, v in REPORT_CATEGORIES.items():
        texts += [k, *v, f"Think of a {k}. Answer in one word."]
    texts += [INTROSPECTION_QUESTION, EXPLICIT_INTROSPECTION, NEUTRAL_TASK]
    for c in MODULATION_CONCEPTS:
        texts += [c.phrase, c.control_phrase, *c.targets, *c.control_targets]
    texts += CARRIERS + [p for v in MODULATION_PHRASINGS.values() for p in v]
    for it in LOGIC_ITEMS + PLANNING_ITEMS:
        texts += [it.prompt, it.intermediate, *it.answer]
    texts += ["Calculate: ( + ) - = What is", "Let us think step by step. Answer briefly."]
    for f in FLEX_FUNCS.values():
        texts.append(f["template"])
        for a in f["answers"].values():
            texts += a
    texts += FLEX_ARGS + UNRELATED_CONCEPTS + [FLEX_SOURCE_CONTEXT]
    for p, a in SIMPLE_FACTS:
        texts += [p, *a]
    texts += [g["prompt"] + " " + g["good"] + " " + g["bad"] for g in grammar_pairs(200, 0)]
    texts += BROADCAST_TEMPLATES + [w for p in BROADCAST_PAIRS for w in p]
    return [t for t in texts if t]


def dataset_manifest(seed: int) -> dict[str, Any]:
    """Provenance of task datasets (counts + names of split items)."""
    sp = two_hop_splits(seed)
    return {
        "two_hop_splits": {k: [t.name for t in v] for k, v in sp.items()},
        "n_report_categories": len(REPORT_CATEGORIES),
        "modulation_concepts": [asdict(c) for c in MODULATION_CONCEPTS],
        "n_logic": len(LOGIC_ITEMS), "n_planning": len(PLANNING_ITEMS),
        "flex_args": FLEX_ARGS, "flex_funcs": list(FLEX_FUNCS),
        "n_simple_facts": len(SIMPLE_FACTS),
        "note": "all task items written for this project; seeds control generated items and splits",
    }
