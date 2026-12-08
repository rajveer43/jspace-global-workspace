"""Pretraining-style corpora for lens fitting and routine-text controls.

* Fitting corpus (dataset A): WikiText-103 ``train`` split, streamed.
* Routine-language control corpus (dataset F-routine): WikiText-103 ``test``
  split, deduplicated against the fitting corpus.
* Task datasets (B-F) are constructed in :mod:`jspace.tasks`.

Filtering: strip, drop empty / heading-only records, require ``min_chars``
characters and a high ASCII fraction, exact-duplicate removal by SHA-1 of the
whitespace-normalised text, and a token-length filter (``>= max_seq_len``
tokens, so every fitting prompt is full length). Sampling is deterministic:
the first ``pool_multiplier * n`` qualifying records are collected and ``n``
are sampled with a seeded RNG. If the Hub is unreachable a small built-in
fallback corpus is used and this is recorded in the provenance.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
from typing import Any

logger = logging.getLogger("jspace")


def _norm_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.strip().lower()).encode()).hexdigest()


def _clean_wikitext(text: str) -> str:
    """Undo WikiText's tokenised spacing (``@-@``, `` , ``) for natural text."""
    t = text.strip()
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" ([,.;:!?)\]'])", r"\1", t)
    t = re.sub(r"([(\[]) ", r"\1", t)
    return t


def _qualifies(text: str, dcfg: dict) -> bool:
    t = text.strip()
    if not t or t.startswith("=") or len(t) < dcfg["min_chars"]:
        return False
    ascii_frac = sum(c.isascii() for c in t) / len(t)
    return ascii_frac >= dcfg["min_ascii_frac"]


def stream_corpus(cfg: dict, tok: Any, n: int, split: str, seed: int,
                  exclude_hashes: set[str] | None = None, min_tokens: int | None = None
                  ) -> tuple[list[str], dict[str, Any]]:
    """Deterministically sample ``n`` filtered documents from WikiText (or fallback)."""
    dcfg = cfg["data"]
    exclude_hashes = exclude_hashes or set()
    min_tokens = min_tokens or cfg["fit"]["max_seq_len"]
    prov: dict[str, Any] = {"source": f"{dcfg['dataset']}/{dcfg['dataset_config']}", "split": split,
                            "seed": seed, "n_requested": n, "min_chars": dcfg["min_chars"],
                            "min_tokens": min_tokens, "dedup": "sha1(normalised text)"}
    pool: list[str] = []
    seen: set[str] = set()
    stats = {"scanned": 0, "rejected_filter": 0, "duplicates": 0, "too_short_tokens": 0, "excluded": 0}
    try:
        if cfg["model"]["model_id"].startswith("__"):
            raise RuntimeError("tiny test model: skip Hub download")
        from datasets import load_dataset

        ds = load_dataset(dcfg["dataset"], dcfg["dataset_config"], split=split, streaming=True)
        target = max(n * dcfg["pool_multiplier"], n)
        for rec in ds:
            stats["scanned"] += 1
            if stats["scanned"] > dcfg["max_stream_records"]:
                break
            if not _qualifies(rec["text"], dcfg):
                stats["rejected_filter"] += 1
                continue
            text = _clean_wikitext(rec["text"])
            h = _norm_hash(text)
            if h in seen:
                stats["duplicates"] += 1
                continue
            if h in exclude_hashes:
                stats["excluded"] += 1
                continue
            if len(tok.encode(text, add_special_tokens=False)) < min_tokens:
                stats["too_short_tokens"] += 1
                continue
            seen.add(h)
            pool.append(text)
            if len(pool) >= target:
                break
        prov["fallback"] = False
    except Exception as exc:  # noqa: BLE001
        if not dcfg["allow_fallback_corpus"]:
            raise
        logger.warning("dataset download failed (%s); using built-in fallback corpus", exc)
        prov["fallback"] = True
        prov["fallback_reason"] = str(exc)[:200]
        prov["source"] = "jspace.data.FALLBACK_PASSAGES"
        half = len(FALLBACK_PASSAGES) // 2
        base = FALLBACK_PASSAGES[:half] if split == dcfg["fit_split"] else FALLBACK_PASSAGES[half:]
        for text in base:
            h = _norm_hash(text)
            if h in seen or h in exclude_hashes:
                continue
            if len(tok.encode(text, add_special_tokens=False)) < min(min_tokens, cfg["fit"]["skip_first"] + 2):
                continue
            seen.add(h)
            pool.append(text)
    rng = random.Random(seed)
    if len(pool) < n:
        logger.warning("only %d documents available (requested %d)", len(pool), n)
    chosen = rng.sample(pool, min(n, len(pool)))
    prov.update(stats)
    prov["pool_size"] = len(pool)
    prov["n_selected"] = len(chosen)
    prov["hashes"] = [_norm_hash(t) for t in chosen]
    return chosen, prov


# Original short passages written for this project (encyclopaedic / narrative
# register). Used only when the Hub is unreachable and in offline tests.
FALLBACK_PASSAGES: list[str] = [
    "The river begins as a narrow stream in the northern hills, where snowmelt gathers in shallow pools before running south through pine forests. Over several hundred kilometres it widens, collecting water from a dozen smaller tributaries, and by the time it reaches the coastal plain it is broad enough to carry cargo barges. Towns grew up at the points where the river could be crossed most easily, and many of them still hold markets on the same squares that traders used centuries ago.",
    "In the early years of the railway, engineers argued about the best width for the track. Some favoured a broad gauge that allowed larger carriages and smoother journeys, while others preferred a narrower gauge that was cheaper to build through difficult terrain. The debate lasted for decades, and in several regions passengers had to change trains at the border because the rails on either side were incompatible. Eventually a single standard was adopted, although a few mountain lines kept their original narrow track.",
    "The library was founded by a group of merchants who believed that knowledge should be available to anyone who could read. Its first collection consisted of a few hundred volumes donated by members, mostly on navigation, law, and agriculture. Within fifty years it had grown into one of the largest public collections in the country, and its reading room, with tall windows and long oak tables, became a meeting place for students, clerks, and visiting scholars.",
    "Bees communicate the location of food through a series of movements often described as a dance. A forager returning to the hive moves in a figure-eight pattern, and the angle of the straight middle section relative to vertical indicates the direction of the flowers relative to the sun. The duration of the waggle portion encodes distance. Other workers follow the dancer closely, sensing the vibrations and odours, and then leave the hive to search the indicated area.",
    "The composer wrote most of his symphonies during the summers, when he rented a small cottage beside a lake and spent the mornings walking in the surrounding woods. He claimed that the melodies came to him while he walked and that he only needed to write them down in the afternoon. His letters, however, show long periods of revision, with entire movements discarded and rewritten several times before he was satisfied with the result.",
    "Volcanic islands form when molten rock rises from deep within the earth and erupts on the ocean floor. Over thousands of years, layers of cooled lava build up until they break the surface of the water. The new land is at first bare and black, but seeds carried by birds and ocean currents gradually establish plants, and within a few centuries the slopes may be covered by dense forest. Coral reefs often grow around the edges, protecting the shore from waves.",
    "During the winter of that year the harbour froze for the first time in living memory. Ships were trapped at their moorings for nearly six weeks, and the town ran short of coal and flour. Residents walked across the ice to the nearby island, and a few enterprising families set up stalls selling hot drinks in the middle of the frozen bay. When the thaw finally came, the ice broke up with a noise that people compared to distant cannon fire.",
    "A good bread dough needs only four ingredients: flour, water, salt, and yeast. The baker mixes them and then kneads the dough to develop the gluten, which gives the bread its structure. After the first rise, the dough is shaped and left to rise again before it goes into a hot oven. The crust forms as the surface dries and browns, while steam inside the loaf expands the soft interior.",
    "The observatory was built on the highest ridge of the mountains, far from the lights of the cities below. Its main telescope, completed after nine years of construction, had a mirror more than two metres across, ground by hand in a workshop near the capital. Astronomers working there catalogued thousands of faint galaxies and measured the speeds at which they were moving away, data that later helped to establish that the universe is expanding.",
    "The treaty ended a war that had lasted nearly a decade and redrawn the borders of several kingdoms. Negotiations took place in a neutral city over the course of two years, with delegations arguing over every village and river crossing. In the final agreement, the larger powers exchanged territories in a way that left none of them fully satisfied, and historians have since argued that the settlement contained the seeds of later conflicts.",
    "Octopuses are known for their intelligence and for their ability to change colour and texture within a fraction of a second. Special cells in their skin contain pigments that can be expanded or contracted by tiny muscles, allowing the animal to blend into rocks, sand, or coral. In laboratory studies, octopuses have opened jars, navigated simple mazes, and recognised individual human keepers, behaviour that has made them a popular subject for research on animal cognition.",
    "The first public clocks were large and inaccurate, often gaining or losing a quarter of an hour each day. They were usually mounted on church towers or town halls, where their bells could be heard across the surrounding fields. Over the following centuries, improvements such as the pendulum and the balance spring made timekeeping far more precise, and by the time railways spread across the continent, towns were able to agree on a common time for their timetables.",
    "Every spring the meadow behind the school filled with wildflowers, and the teachers used it as an outdoor classroom. Children learned to identify the different species, counted the insects that visited each plant, and kept notebooks recording when the first blossoms appeared. Over the years these notebooks formed a surprisingly detailed record, and a local scientist later used them to show that flowering had begun earlier as the climate warmed.",
    "The bridge was designed to carry both trains and road traffic across the estuary, a distance of almost two kilometres. Its engineers faced strong tides, soft mud, and frequent storms, and the foundations had to be sunk deep below the river bed using pressurised chambers in which workers laboured for hours at a time. Several men fell ill from the pressure changes, a condition that was poorly understood at the time and that led to new safety rules.",
    "Paper was first made from a pulp of plant fibres that was spread thinly over a fine screen and left to dry. The technique spread slowly along trade routes, reaching new regions over several centuries. Early paper mills were built beside rivers so that water wheels could power the hammers that beat rags into pulp. As demand grew with the spread of printing, mill owners searched for cheaper materials and eventually turned to wood.",
    "The village festival takes place at the end of the harvest, when the last of the grain has been brought in from the fields. Families decorate their doors with sheaves of wheat and ribbons, and in the evening a long procession winds through the narrow streets towards the square. There, musicians play traditional tunes while older residents tell stories about festivals of the past, and the celebration usually continues until well after midnight.",
    "Glaciers move slowly downhill under their own weight, carving deep valleys as they grind against the rock beneath them. When a glacier retreats, it leaves behind a landscape of polished stone, scattered boulders, and long ridges of gravel. Lakes often fill the hollows that the ice has scooped out. Geologists can read the history of past ice ages in these features, estimating how thick the ice once was and how far it reached.",
    "The merchant kept a careful ledger of every transaction, noting the date, the goods, the price, and the name of the buyer. These ledgers, preserved in a family archive for more than three hundred years, give historians a rare view of everyday trade: the cost of cloth and spices, the seasons when prices rose and fell, and the networks of credit that linked traders in distant ports. Some pages even include notes about storms and shipwrecks.",
    "Sound travels through the air as a series of pressure waves, regions where molecules are pushed slightly closer together followed by regions where they are spread slightly apart. The pitch we hear depends on how many of these waves reach the ear each second, while loudness depends on the size of the pressure changes. In water sound travels more than four times faster than in air, which is why whales can communicate across very large distances.",
    "After the factory closed, the town struggled for many years. Young people moved away to find work in the cities, shops on the main street stood empty, and the old brick buildings by the canal slowly fell into disrepair. Eventually a group of residents formed a cooperative to convert the factory into workshops and studios. Artists, carpenters, and small food producers moved in, and visitors began to return on weekends to browse the markets held in the former loading yard.",
    "The expedition set out in early summer with twelve members, four sledges, and enough supplies for three months. Their goal was to map the interior of the ice sheet, which no one had crossed before. Progress was slow; crevasses forced long detours, and storms kept them in their tents for days at a time. When they finally reached the far coast, they had travelled more than five hundred kilometres and gathered measurements that scientists would study for decades.",
    "Chess is played on a board of sixty-four squares arranged in eight rows and eight columns. Each player begins with sixteen pieces: a king, a queen, two rooks, two bishops, two knights, and eight pawns. The goal is to place the opposing king in a position where it is attacked and cannot escape. Although the rules are simple to learn, the number of possible games is so large that players continue to discover new ideas after centuries of study.",
    "The hospital opened with only forty beds and a small staff of nurses who lived in rooms above the wards. In its first winter an epidemic swept through the city, and the building was soon overcrowded, with patients lying in the corridors. The experience convinced the city council to fund a larger hospital, which was designed with wide windows and separate wards to improve ventilation, ideas that reflected a growing understanding of how disease spread.",
    "Many birds migrate thousands of kilometres each year between their breeding grounds and their winter homes. They navigate using a combination of cues, including the position of the sun, the patterns of the stars, the earth's magnetic field, and familiar landmarks such as coastlines and mountain ranges. Young birds often make their first journey without adults, relying on instinct, and yet they usually arrive at the same regions as previous generations.",
]
