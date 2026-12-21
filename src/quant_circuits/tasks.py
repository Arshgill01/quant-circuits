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
# Note: Qwen3 tokenizes digits individually (1 token per digit, separate from spaces),
# so prompts end with a trailing space and targets are single digits ("0"-"9").
ARITH_RAW: list[tuple[str, str, str]] = [
    ("Compute: 3 + 4 = ", "7", "6"),
    ("Compute: 2 + 6 = ", "8", "9"),
    ("Compute: 5 + 4 = ", "9", "8"),
    ("Compute: 1 + 5 = ", "6", "7"),
    ("Compute: 2 + 3 = ", "5", "6"),
    ("Compute: 9 - 4 = ", "5", "4"),
    ("Compute: 8 - 5 = ", "3", "2"),
    ("Compute: 9 - 2 = ", "7", "6"),
    ("Compute: 7 - 3 = ", "4", "5"),
    ("Compute: 8 - 2 = ", "6", "5"),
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
    ("If x = 2, then 3 * x + 1 = ", "7", "6"),
    ("If x = 3, then 2 * x + 2 = ", "8", "7"),
    ("If x = 4, then 2 * x - 3 = ", "5", "4"),
    ("If x = 5, then 2 * x - 1 = ", "9", "8"),
    ("If x = 6, then x / 2 + 3 = ", "6", "5"),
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
