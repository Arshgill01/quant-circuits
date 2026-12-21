"""Clean single-token mechanistic interpretability task suites.

Reused across Day 1 (Silent Drift), Day 2 (Logit Lens), and Day 3 (Activation Patching)
so every day builds directly on the exact same prompts and tokens.

Every prompt has an explicit (correct, distractor) answer pair filtered programmatically
to guarantee both encode to a single token under the model's tokenizer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContrastivePrompt:
    prompt: str
    correct: str
    distractor: str
    task: str


# 1. Factual Recall (country -> capital, country -> language/currency, scientist -> discovery)
FACTUAL_RAW: list[tuple[str, str, str]] = [
    ("The capital of France is", " Paris", " London"),
    ("The capital of Japan is", " Tokyo", " Beijing"),
    ("The capital of Germany is", " Berlin", " Vienna"),
    ("The capital of Italy is", " Rome", " Milan"),
    ("The capital of Spain is", " Madrid", " Lisbon"),
    ("The capital of Brazil is", " Brasil", " Rio"),
    ("The capital of Canada is", " Ottawa", " Toronto"),
    ("The capital of Australia is", " Canberra", " Sydney"),
    ("The capital of Egypt is", " Cairo", " Tunis"),
    ("The capital of Russia is", " Moscow", " Kiev"),
    ("The capital of India is", " New", " Mumbai"),
    ("The capital of Greece is", " Athens", " Rome"),
    ("The capital of Sweden is", " Stockholm", " Oslo"),
    ("The capital of Norway is", " Oslo", " Stockholm"),
    ("The capital of Poland is", " Warsaw", " Prague"),
    ("The capital of Austria is", " Vienna", " Zurich"),
    ("The capital of Ireland is", " Dublin", " London"),
    ("The capital of Portugal is", " Lisbon", " Madrid"),
    ("The capital of Mexico is", " Mexico", " Lima"),
    ("The capital of South Korea is", " Seoul", " Tokyo"),
    ("The Eiffel Tower is located in the city of", " Paris", " Rome"),
    ("The Colosseum is located in the city of", " Rome", " Athens"),
    ("The Statue of Liberty is located in", " New", " Boston"),
    ("Mount Fuji is located in the country of", " Japan", " China"),
    ("The Great Wall is located in", " China", " India"),
    ("The Pyramids of Giza are located in", " Egypt", " Greece"),
    ("The Amazon River flows primarily through", " Brazil", " Mexico"),
    ("The chemical symbol for gold is", " Au", " Ag"),
    ("The chemical symbol for silver is", " Ag", " Au"),
    ("The chemical symbol for iron is", " Fe", " Ir"),
    ("The chemical symbol for sodium is", " Na", " So"),
    ("The chemical symbol for potassium is", " K", " P"),
    ("The chemical symbol for oxygen is", " O", " H"),
    ("The chemical symbol for carbon is", " C", " Ca"),
    ("The chemical symbol for water is H2", "O", "C"),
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
    ("The Louvre museum is in", " Paris", " London"),
    ("Big Ben is a famous clock tower in", " London", " Paris"),
    ("The Taj Mahal is located in", " India", " Egypt"),
    ("The Golden Gate Bridge is located in San", " Francisco", " Diego"),
]

# 2. IOI (Indirect Object Identification) — classic induction/copy-head circuit benchmark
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

# 3. Clean single-token arithmetic / symbolic reasoning
ARITH_RAW: list[tuple[str, str, str]] = [
    ("Compute the sum: 12 + 7 =", " 19", " 18"),
    ("Compute the sum: 15 + 8 =", " 23", " 22"),
    ("Compute the sum: 24 + 13 =", " 37", " 36"),
    ("Compute the sum: 31 + 18 =", " 49", " 48"),
    ("Compute the sum: 42 + 19 =", " 61", " 60"),
    ("Compute the sum: 56 + 17 =", " 73", " 72"),
    ("Compute the sum: 64 + 28 =", " 92", " 91"),
    ("Compute the sum: 19 + 25 =", " 44", " 43"),
    ("Compute the difference: 50 - 17 =", " 33", " 32"),
    ("Compute the difference: 83 - 29 =", " 54", " 55"),
    ("Compute the difference: 71 - 36 =", " 35", " 36"),
    ("Compute the difference: 95 - 48 =", " 47", " 48"),
    ("Compute the product: 7 * 8 =", " 56", " 54"),
    ("Compute the product: 9 * 6 =", " 54", " 56"),
    ("Compute the product: 8 * 9 =", " 72", " 74"),
    ("Compute the product: 7 * 9 =", " 63", " 64"),
    ("Compute the product: 6 * 7 =", " 42", " 48"),
    ("Compute the product: 12 * 5 =", " 60", " 55"),
    ("Compute the product: 11 * 8 =", " 88", " 89"),
    ("Compute the product: 9 * 9 =", " 81", " 82"),
    ("If x = 7, then 3 * x + 2 =", " 23", " 21"),
    ("If x = 5, then 4 * x - 3 =", " 17", " 18"),
    ("If x = 9, then 2 * x + 6 =", " 24", " 22"),
    ("If x = 8, then 5 * x - 4 =", " 36", " 35"),
    ("The next number in the sequence 2, 4, 8, 16, 32 is", " 64", " 62"),
    ("The next number in the sequence 3, 6, 9, 12, 15 is", " 18", " 17"),
    ("The next number in the sequence 5, 10, 15, 20, 25 is", " 30", " 35"),
    ("The next number in the sequence 1, 4, 9, 16, 25 is", " 36", " 35"),
    ("The square root of 64 is", " 8", " 6"),
    ("The square root of 81 is", " 9", " 8"),
    ("The square root of 49 is", " 7", " 6"),
    ("The square root of 36 is", " 6", " 9"),
]


def build_task_suites(tokenizer) -> dict[str, list[dict]]:
    """Build single-token verified contrastive prompts for Factual, IOI, and Arithmetic."""
    raw_by_task: dict[str, list[ContrastivePrompt]] = {
        "factual": [ContrastivePrompt(p, c, d, "factual") for p, c, d in FACTUAL_RAW],
        "ioi": [],
        "arithmetic": [ContrastivePrompt(p, c, d, "arithmetic") for p, c, d in ARITH_RAW],
    }

    for i, (a, b) in enumerate(IOI_NAMES):
        for j, tmpl in enumerate(IOI_TEMPLATES):
            if (i + j) % 2 == 0:
                prompt = tmpl.format(A=a, B=b)
                raw_by_task["ioi"].append(ContrastivePrompt(prompt, f" {a}", f" {b}", "ioi"))
            else:
                prompt = tmpl.format(A=b, B=a)
                raw_by_task["ioi"].append(ContrastivePrompt(prompt, f" {b}", f" {a}", "ioi"))

    verified: dict[str, list[dict]] = {}
    for task_name, items in raw_by_task.items():
        kept = []
        for item in items:
            c_ids = tokenizer.encode(item.correct, add_special_tokens=False)
            d_ids = tokenizer.encode(item.distractor, add_special_tokens=False)
            if len(c_ids) == 1 and len(d_ids) == 1 and c_ids[0] != d_ids[0]:
                kept.append(
                    {
                        "prompt": item.prompt,
                        "correct": item.correct,
                        "distractor": item.distractor,
                        "correct_id": c_ids[0],
                        "distractor_id": d_ids[0],
                    }
                )
        verified[task_name] = kept
    return verified
