"""Expanded single-token contrastive mechanistic interpretability task suites.

5 distinct cognitive circuits (~250+ verified prompts total):
1. factual   — direct factual recall (entity -> attribute)
2. ioi       — indirect object identification (copy / name-mover / S-inhibition heads)
3. arithmetic— single-digit symbolic arithmetic & modular math (Qwen3 single-digit safe)
4. multihop  — two-hop latent bridge reasoning (entity -> country -> language/currency/continent)
5. code_copy — in-context Python variable lookup / induction copy circuit

Also includes clean/corrupted prompt pairs for Phase 2 causal activation patching!
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContrastivePrompt:
    prompt: str
    correct: str
    distractor: str
    task: str
    corrupted_prompt: str | None = None


FACTUAL_RAW: list[tuple[str, str, str]] = [
    ("The capital of France is", " Paris", " London"),
    ("The capital of Japan is", " Tokyo", " Beijing"),
    ("The capital of Germany is", " Berlin", " Vienna"),
    ("The capital of Italy is", " Rome", " Milan"),
    ("The capital of Spain is", " Madrid", " Lisbon"),
    ("The capital of Canada is", " Ottawa", " Toronto"),
    ("The capital of Australia is", " Canberra", " Sydney"),
    ("The capital of Egypt is", " Cairo", " Tunis"),
    ("The capital of Russia is", " Moscow", " Kiev"),
    ("The capital of Greece is", " Athens", " Rome"),
    ("The capital of Sweden is", " Stockholm", " Oslo"),
    ("The capital of Norway is", " Oslo", " Stockholm"),
    ("The capital of Poland is", " Warsaw", " Prague"),
    ("The capital of Austria is", " Vienna", " Zurich"),
    ("The capital of Ireland is", " Dublin", " London"),
    ("The capital of Portugal is", " Lisbon", " Madrid"),
    ("The capital of Mexico is", " Mexico", " Lima"),
    ("The capital of South Korea is", " Seoul", " Tokyo"),
    ("The capital of China is", " Beijing", " Shanghai"),
    ("The capital of Argentina is", " Buenos", " Lima"),
    ("The capital of Turkey is", " Ankara", " Istanbul"),
    ("The capital of Netherlands is", " Amsterdam", " Brussels"),
    ("The capital of Belgium is", " Brussels", " Amsterdam"),
    ("The capital of Switzerland is", " Bern", " Zurich"),
    ("The capital of Finland is", " Helsinki", " Oslo"),
    ("The capital of Denmark is", " Copenhagen", " Stockholm"),
    ("The Eiffel Tower is located in the city of", " Paris", " Rome"),
    ("The Colosseum is located in the city of", " Rome", " Athens"),
    ("Mount Fuji is located in the country of", " Japan", " China"),
    ("The Great Wall is located in", " China", " India"),
    ("The Pyramids of Giza are located in", " Egypt", " Greece"),
    ("The Amazon River flows primarily through", " Brazil", " Mexico"),
    ("The Louvre museum is in", " Paris", " London"),
    ("Big Ben is a famous clock tower in", " London", " Paris"),
    ("The Taj Mahal is located in", " India", " Egypt"),
    ("The Golden Gate Bridge is located in San", " Francisco", " Diego"),
    ("The chemical symbol for gold is", " Au", " Ag"),
    ("The chemical symbol for silver is", " Ag", " Au"),
    ("The chemical symbol for iron is", " Fe", " Ir"),
    ("The chemical symbol for sodium is", " Na", " So"),
    ("The chemical symbol for potassium is", " K", " P"),
    ("The chemical symbol for oxygen is", " O", " H"),
    ("The chemical symbol for carbon is", " C", " Ca"),
    ("The chemical symbol for copper is", " Cu", " Co"),
    ("The chemical symbol for mercury is", " Hg", " Me"),
    ("The chemical symbol for lead is", " Pb", " Le"),
    ("William Shakespeare wrote the play", " Hamlet", " Odyssey"),
    ("Albert Einstein developed the theory of", " relativity", " gravity"),
    ("Isaac Newton formulated the laws of", " motion", " relativity"),
    ("Charles Darwin wrote On the Origin of", " Species", " Life"),
    ("The largest planet in our solar system is", " Jupiter", " Saturn"),
    ("The planet closest to the Sun is", " Mercury", " Venus"),
    ("The Red Planet is another name for", " Mars", " Venus"),
    ("The currency of Japan is the", " yen", " euro"),
    ("The currency of the United Kingdom is the", " pound", " euro"),
    ("The official language of Brazil is", " Portuguese", " Spanish"),
    ("The official language of Argentina is", " Spanish", " Portuguese"),
    ("The official language of France is", " French", " German"),
    ("The official language of Germany is", " German", " French"),
    ("The official language of Japan is", " Japanese", " Chinese"),
]

IOI_NAMES = [
    ("Mary", "John"),
    ("Sarah", "David"),
    ("Emma", "James"),
    ("Anna", "Robert"),
    ("Lisa", "Michael"),
    ("Kate", "Daniel"),
    ("Laura", "Thomas"),
    ("Emily", "Paul"),
    ("Claire", "Mark"),
    ("Grace", "Peter"),
    ("Alice", "Kevin"),
    ("Helen", "Brian"),
    ("Rachel", "Chris"),
    ("Hannah", "Alex"),
    ("Sophia", "Lucas"),
    ("Chloe", "Adam"),
]

IOI_TEMPLATES = [
    "When {A} and {B} went to the store, {B} gave a drink to",
    "After {A} and {B} arrived at the park, {B} handed the keys to",
    "While {A} and {B} were talking in the kitchen, {B} passed the salt to",
    "Because {A} and {B} finished the project early, {B} sent a message to",
]

ARITH_RAW: list[tuple[str, str, str]] = [
    ("Compute: 3 + 4 = ", "7", "6"),
    ("Compute: 2 + 6 = ", "8", "9"),
    ("Compute: 5 + 4 = ", "9", "8"),
    ("Compute: 1 + 5 = ", "6", "7"),
    ("Compute: 2 + 3 = ", "5", "6"),
    ("Compute: 4 + 4 = ", "8", "6"),
    ("Compute: 3 + 6 = ", "9", "8"),
    ("Compute: 1 + 2 = ", "3", "4"),
    ("Compute: 9 - 4 = ", "5", "4"),
    ("Compute: 8 - 5 = ", "3", "2"),
    ("Compute: 9 - 2 = ", "7", "6"),
    ("Compute: 7 - 3 = ", "4", "5"),
    ("Compute: 8 - 2 = ", "6", "5"),
    ("Compute: 9 - 7 = ", "2", "3"),
    ("Compute: 6 - 5 = ", "1", "2"),
    ("Compute: 2 * 4 = ", "8", "6"),
    ("Compute: 3 * 3 = ", "9", "6"),
    ("Compute: 2 * 3 = ", "6", "5"),
    ("Compute: 8 / 2 = ", "4", "3"),
    ("Compute: 9 / 3 = ", "3", "4"),
    ("Compute: 14 / 2 = ", "7", "6"),
    ("Compute: 18 / 2 = ", "9", "8"),
    ("Compute: 24 / 4 = ", "6", "8"),
    ("Compute: 35 / 5 = ", "7", "6"),
    ("Compute: 45 / 9 = ", "5", "6"),
    ("Compute: 56 / 7 = ", "8", "7"),
    ("Compute: 63 / 7 = ", "9", "8"),
    ("Compute: 48 / 8 = ", "6", "7"),
    ("Compute: 42 / 7 = ", "6", "7"),
    ("Compute: 32 / 4 = ", "8", "6"),
    ("If x = 2, then 3 * x + 1 = ", "7", "6"),
    ("If x = 3, then 2 * x + 2 = ", "8", "7"),
    ("If x = 4, then 2 * x - 3 = ", "5", "4"),
    ("If x = 5, then 2 * x - 1 = ", "9", "8"),
    ("If x = 6, then x / 2 + 3 = ", "6", "5"),
    ("If x = 8, then x / 2 - 1 = ", "3", "4"),
    ("The square root of 64 is ", "8", "6"),
    ("The square root of 81 is ", "9", "8"),
    ("The square root of 49 is ", "7", "6"),
    ("The square root of 36 is ", "6", "9"),
    ("The square root of 25 is ", "5", "4"),
    ("The square root of 16 is ", "4", "8"),
    ("The remainder when 17 is divided by 5 is ", "2", "3"),
    ("The remainder when 23 is divided by 7 is ", "2", "4"),
    ("The remainder when 29 is divided by 6 is ", "5", "4"),
    ("The remainder when 31 is divided by 8 is ", "7", "6"),
    ("The units digit of 17 + 18 is ", "5", "4"),
    ("The units digit of 7 * 9 is ", "3", "4"),
    ("The units digit of 8 * 7 is ", "6", "4"),
    ("The units digit of 6 * 8 is ", "8", "6"),
]

# 4. Multi-hop latent reasoning (requires resolving intermediate bridge entity internally)
MULTIHOP_RAW: list[tuple[str, str, str]] = [
    ("The official language of the country containing the Eiffel Tower is", " French", " German"),
    ("The official language of the country containing Mount Fuji is", " Japanese", " Chinese"),
    ("The official language of the country containing the Colosseum is", " Italian", " Spanish"),
    ("The official language of the country containing the Great Wall is", " Chinese", " Japanese"),
    ("The official language of the country containing Berlin is", " German", " French"),
    ("The official language of the country containing Madrid is", " Spanish", " French"),
    ("The official language of the country containing Lisbon is", " Portuguese", " Spanish"),
    ("The official language of the country containing Moscow is", " Russian", " German"),
    ("The official language of the country containing Seoul is", " Korean", " Japanese"),
    ("The official language of the country containing Athens is", " Greek", " Italian"),
    ("The official language of the country containing Stockholm is", " Swedish", " Norwegian"),
    ("The official language of the country containing Warsaw is", " Polish", " Russian"),
    ("The currency used in the city of Tokyo is the", " yen", " euro"),
    ("The currency used in the city of London is the", " pound", " euro"),
    ("The currency used in the city of Paris is the", " euro", " pound"),
    ("The currency used in the city of Berlin is the", " euro", " dollar"),
    ("The currency used in the city of New York is the", " dollar", " euro"),
    ("The currency used in the city of Beijing is the", " yuan", " yen"),
    ("The currency used in the city of Moscow is the", " ruble", " euro"),
    ("The currency used in the city of Mumbai is the", " rupee", " yen"),
    ("The continent where the Eiffel Tower stands is", " Europe", " Asia"),
    ("The continent where Mount Fuji stands is", " Asia", " Europe"),
    ("The continent where the Pyramids of Giza stand is", " Africa", " Asia"),
    ("The continent where the Amazon River flows is South", " America", " Africa"),
    ("The continent where the Sydney Opera House stands is", " Australia", " Europe"),
    ("The continent where the Taj Mahal stands is", " Asia", " Africa"),
    ("The continent where the Colosseum stands is", " Europe", " Africa"),
    ("The continent where the Statue of Liberty stands is North", " America", " Europe"),
    ("The capital of the country where the Louvre is located is", " Paris", " London"),
    ("The capital of the country where Big Ben is located is", " London", " Paris"),
    ("The capital of the country where Mount Fuji is located is", " Tokyo", " Seoul"),
    ("The capital of the country where the Colosseum is located is", " Rome", " Athens"),
    ("The capital of the country where the Parthenon is located is", " Athens", " Rome"),
    ("The capital of the country where the Brandenburg Gate is located is", " Berlin", " Vienna"),
    ("The capital of the country where the Kremlin is located is", " Moscow", " Warsaw"),
    ("The capital of the country where the Pyramids of Giza are located is", " Cairo", " Athens"),
    ("The author of Hamlet was born in the country of", " England", " France"),
    ("The scientist who developed relativity was born in", " Germany", " France"),
    ("The planet named after the Roman god of war is", " Mars", " Jupiter"),
    ("The largest city in the country whose capital is Tokyo is", " Tokyo", " Seoul"),
]

# 5. In-context Python variable lookup / induction copy circuit
CODE_PAIRS = [
    ("alpha", "beta", "red", "blue"),
    ("first", "second", "cat", "dog"),
    ("left", "right", "gold", "silver"),
    ("north", "south", "apple", "pear"),
    ("item_a", "item_b", "river", "ocean"),
    ("key_one", "key_two", "stone", "wood"),
    ("src", "dst", "green", "black"),
    ("node_x", "node_y", "tiger", "eagle"),
    ("val_1", "val_2", "piano", "flute"),
    ("box_a", "box_b", "winter", "summer"),
    ("port_a", "port_b", "iron", "copper"),
    ("host_1", "host_2", "moon", "star"),
]


def build_task_suites(tokenizer) -> dict[str, list[dict]]:
    """Build single-token verified contrastive prompts across all 5 suites."""
    raw_by_task: dict[str, list[ContrastivePrompt]] = {
        "factual": [ContrastivePrompt(p, c, d, "factual") for p, c, d in FACTUAL_RAW],
        "ioi": [],
        "arithmetic": [ContrastivePrompt(p, c, d, "arithmetic") for p, c, d in ARITH_RAW],
        "multihop": [ContrastivePrompt(p, c, d, "multihop") for p, c, d in MULTIHOP_RAW],
        "code_copy": [],
    }

    for i, (a, b) in enumerate(IOI_NAMES):
        for j, tmpl in enumerate(IOI_TEMPLATES):
            if (i + j) % 2 == 0:
                clean = tmpl.format(A=a, B=b)
                # Corrupted swaps subject -> flips answer to B
                corr = tmpl.format(A=b, B=a)
                raw_by_task["ioi"].append(ContrastivePrompt(clean, f" {a}", f" {b}", "ioi", corr))
            else:
                clean = tmpl.format(A=b, B=a)
                corr = tmpl.format(A=a, B=b)
                raw_by_task["ioi"].append(ContrastivePrompt(clean, f" {b}", f" {a}", "ioi", corr))

    for var1, var2, val1, val2 in CODE_PAIRS:
        # Query var1
        p1 = f'{var1} = "{val1}"\n{var2} = "{val2}"\n# value of {var1}:\nassert {var1} == "'
        c1 = f'{var1} = "{val1}"\n{var2} = "{val2}"\n# value of {var2}:\nassert {var2} == "'
        raw_by_task["code_copy"].append(ContrastivePrompt(p1, val1, val2, "code_copy", c1))
        # Query var2
        p2 = f'{var1} = "{val1}"\n{var2} = "{val2}"\n# value of {var2}:\nassert {var2} == "'
        c2 = f'{var1} = "{val1}"\n{var2} = "{val2}"\n# value of {var1}:\nassert {var1} == "'
        raw_by_task["code_copy"].append(ContrastivePrompt(p2, val2, val1, "code_copy", c2))
        # Reassignment test (tests recency / override circuit!)
        p3 = f'{var1} = "{val2}"\n{var1} = "{val1}"\nassert {var1} == "'
        c3 = f'{var1} = "{val1}"\n{var1} = "{val2}"\nassert {var1} == "'
        raw_by_task["code_copy"].append(ContrastivePrompt(p3, val1, val2, "code_copy", c3))
        # Indirection test (b = a)
        p4 = f'{var1} = "{val1}"\n{var2} = "{val2}"\nres = {var1}\nassert res == "'
        c4 = f'{var1} = "{val1}"\n{var2} = "{val2}"\nres = {var2}\nassert res == "'
        raw_by_task["code_copy"].append(ContrastivePrompt(p4, val1, val2, "code_copy", c4))

    verified: dict[str, list[dict]] = {}
    for task_name, items in raw_by_task.items():
        kept = []
        for item in items:
            c_ids = tokenizer.encode(item.correct, add_special_tokens=False)
            d_ids = tokenizer.encode(item.distractor, add_special_tokens=False)
            if len(c_ids) == 1 and len(d_ids) == 1 and c_ids[0] != d_ids[0]:
                entry = {
                    "prompt": item.prompt,
                    "correct": item.correct,
                    "distractor": item.distractor,
                    "correct_id": c_ids[0],
                    "distractor_id": d_ids[0],
                }
                if item.corrupted_prompt is not None:
                    entry["corrupted_prompt"] = item.corrupted_prompt
                kept.append(entry)
        verified[task_name] = kept
    return verified
