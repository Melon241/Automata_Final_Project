import json
import random

INPUT_FILE = "../Data/matches.jsonl"
OUTPUT_FILE = "training_data.jsonl"

SNAPSHOTS_PER_TEAM = 12        # random draft-states sampled per team per match
NEGATIVES_PER_SNAPSHOT = 10

ALL_HEROES = [
    "Aamon", "Akai", "Aldous", "Alice", "Alpha", "Alucard", "Angela", "Argus",
    "Arlott", "Atlas", "Aulus", "Aurora", "Badang", "Balmond", "Bane", "Barats",
    "Baxia", "Beatrix", "Belerick", "Benedetta", "Brody", "Bruno", "Carmilla",
    "Cecilion", "Chang'e", "Chip", "Chou", "Cici", "Claude", "Clint", "Cyclops",
    "Diggie", "Dyrroth", "Edith", "Esmeralda", "Estes", "Eudora", "Fanny",
    "Faramis", "Floryn", "Franco", "Fredrinn", "Freya", "Gatotkaca", "Gloo",
    "Gord", "Granger", "Grock", "Guinevere", "Gusion", "Hanabi", "Hanzo",
    "Harith", "Harley", "Hayabusa", "Helcurt", "Hilda", "Hirara", "Hylos",
    "Irithel", "Ixia", "Jawhead", "Johnson", "Joy", "Julian", "Kadita",
    "Kagura", "Kaja", "Kalea", "Karina", "Karrie", "Khaleed", "Khufra",
    "Kimmy", "Lancelot", "Lapu-Lapu", "Layla", "Leomord", "Lesley", "Ling",
    "Lolita", "Lukas", "Lunox", "Luo Yi", "Lylia", "Marcel", "Martis",
    "Masha", "Mathilda", "Melissa", "Minotaur", "Minsitthar", "Miya",
    "Moskov", "Nana", "Natan", "Natalia", "Nolan", "Novaria", "Obsidia",
    "Odette", "Paquito", "Pharsa", "Phoveus", "Popol and Kupa", "Rafaela",
    "Roger", "Ruby", "Saber", "Selena", "Silvanna", "Sora", "Sun", "Suyou",
    "Terizla", "Thamuz", "Tigreal", "Uranus", "Vale", "Valentina", "Valir",
    "Vexana", "Wanwan", "X.Borg", "Xavier", "Yi Sun-shin", "Yin", "Yve",
    "Yu Zhong", "Zetian", "Zhask", "Zhuxin", "Zilong"
]


def get_team_heroes(match):
    teams = {"team_a": [], "team_b": []}
    for player in match["players"]:
        hero = normalize_hero(player["hero"])
        if hero:
            teams[player["team"]].append(hero)
    return teams


def normalize_hero(name):
    mapping = {
        "Popol & Kupa": "Popol and Kupa",
        "Yi Sun Shin": "Yi Sun-shin",
        "Lapu Lapu": "Lapu-Lapu",
    }
    return mapping.get(name, name)


def pad(heroes, size):
    heroes = list(heroes) + ["NONE"] * (size - len(heroes))
    return heroes[:size]


def random_subset(heroes, max_size):
    size = random.randint(0, min(max_size, len(heroes)))
    return random.sample(heroes, size)


def generate_snapshots(focus_team, enemy_team):
    """
    focus_team = the side we are generating a 'what should this team pick'
                 sample for (their known heroes become the 'ally_*' columns)
    enemy_team = the opposing side (their known heroes become 'enemy_*')

    We don't have real pick/ban order, so instead of enumerating every
    combination (which explodes once you add the enemy side), we sample
    random partial-draft snapshots: a random subset of the focus team's
    heroes ("already picked") and a random subset of the enemy team's
    heroes ("what the enemy has shown so far").
    """
    samples = []

    for _ in range(SNAPSHOTS_PER_TEAM):
        ally_known = random_subset(focus_team, 4)
        remaining = [h for h in focus_team if h not in ally_known]
        if not remaining:
            continue

        enemy_known = random_subset(enemy_team, 5)

        ally_padded = pad(sorted(ally_known), 5)
        enemy_padded = pad(sorted(enemy_known), 5)

        base = {}
        for i in range(5):
            base[f"ally_{i + 1}"] = ally_padded[i]
        for i in range(5):
            base[f"enemy_{i + 1}"] = enemy_padded[i]

        # Positive samples: heroes the focus team actually picked later
        for hero in remaining:
            samples.append({**base, "candidate_hero": hero, "label": 1})

        # Negative samples: heroes never on the focus team at all
        negatives_pool = [h for h in ALL_HEROES if h not in focus_team]
        negatives = random.sample(
            negatives_pool, min(NEGATIVES_PER_SNAPSHOT, len(negatives_pool))
        )
        for hero in negatives:
            samples.append({**base, "candidate_hero": hero, "label": 0})

    return samples


all_samples = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        match = json.loads(line)
        teams = get_team_heroes(match)

        if len(teams["team_a"]) < 2 or len(teams["team_b"]) < 2:
            continue

        # Generate once with team_a as "focus" (ally) and team_b as enemy,
        # and once with the sides reversed, so the model learns a symmetric
        # function that works for either team.
        all_samples.extend(generate_snapshots(teams["team_a"], teams["team_b"]))
        all_samples.extend(generate_snapshots(teams["team_b"], teams["team_a"]))

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for sample in all_samples:
        f.write(json.dumps(sample) + "\n")

print(f"Generated {len(all_samples):,} samples")