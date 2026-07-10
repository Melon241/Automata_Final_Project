from engine.recommender import HeroRecommender
from engine.draft_session import DraftSession

recommender = HeroRecommender(
    "model/hero_predictor.cbm",
    "scripts/hero_database.csv"
)

session = DraftSession(recommender)


def resolve_hero_name(prompt_label, allow_skip=False):
    """
    Ask for a hero name, with case-insensitive exact match and
    partial-match suggestions. Shared by both the ban phase and the
    pick loop so the OCR/GUI layer can reuse the same input contract.
    Returns None only if allow_skip=True and the user leaves it blank.
    """
    while True:
        hero_input = input(prompt_label).strip()

        if not hero_input:
            if allow_skip:
                return None
            continue

        # 1. Exact or case-insensitive match check
        matches = [
            h for h in recommender.hero_names
            if h.lower() == hero_input.lower()
        ]
        if len(matches) == 1:
            return matches[0]

        # 2. Partial match suggestion lookup
        suggestions = [
            h for h in recommender.hero_names
            if hero_input.lower() in h.lower()
        ]

        if suggestions:
            print("Hero not found. Did you mean:")
            for i, h in enumerate(suggestions, 1):
                print(f"{i}. {h}")

            choice = input("Enter number, or type again (or leave blank to go back): ").strip()

            if choice.isdigit():
                index = int(choice) - 1
                if 0 <= index < len(suggestions):
                    return suggestions[index]
        else:
            print("Hero not found. Please enter again.")


print("=== MLBB Draft Predictor ===")

# --- Ban phase: 5 bans for me, 5 bans for the enemy ---
# Functionally a ban is a ban (unavailable to both sides either way), but
# we ask per-side to match how the draft actually plays out and how the
# OCR/GUI layer will feed data in turn-by-turn.
print("\n=== Ban Phase (5 per side) ===")
print("Press Enter on a blank ban to skip it if fewer than 5 were used.")

for side, count in (("me", 5), ("enemy", 5)):
    for i in range(1, count + 1):
        while True:
            hero = resolve_hero_name(
                f"{side.capitalize()} ban {i}/5 (blank to skip): ",
                allow_skip=True,
            )
            if hero is None:
                break

            outcome = session.add_ban(hero, side)
            if outcome["success"]:
                break
            print(f"  Couldn't ban {hero}: {outcome['error']}")

print(f"\nBanned heroes ({len(session.banned_heroes)}): "
      f"{', '.join(session.banned_heroes) or '-'}")

# --- Pick phase ---
print("\n=== Pick Phase ===")
print("Enter a hero, or 'exit' to quit.")

while True:
    side = input("\nWho picked? (me / enemy / exit): ").strip().lower()

    if side == "exit":
        break

    if side not in ("me", "enemy"):
        print("Please type 'me', 'enemy', or 'exit'.")
        continue

    hero = resolve_hero_name("Hero name: ")

    # Ask which lane this hero is being locked into for this pick.
    # Heroes with only one possible lane skip the prompt.
    hero_lanes = recommender.knowledge.heroes[hero].get("lanes", [])

    if len(hero_lanes) == 1:
        lane = hero_lanes[0]
        print(f"Lane: {lane} (only lane {hero} plays)")
    else:
        while True:
            print(f"{hero} can play: {', '.join(f'{i+1}. {l}' for i, l in enumerate(hero_lanes))}")
            lane_input = input("Which lane is this pick for? ").strip()

            lane_matches = [l for l in hero_lanes if l.lower() == lane_input.lower()]
            if lane_matches:
                lane = lane_matches[0]
                break

            if lane_input.isdigit():
                index = int(lane_input) - 1
                if 0 <= index < len(hero_lanes):
                    lane = hero_lanes[index]
                    break

            print("Please enter a valid lane for this hero.")

    # Process choices down to active recommendation tracks
    if side == "me":
        outcome = session.add_my_pick(hero, lane)
    else:
        outcome = session.add_enemy_pick(hero, lane)

    if not outcome["success"]:
        print(f"\nCouldn't add {hero} ({lane}): {outcome['error']}")
        continue

    if side == "me":
        results = session.suggest_for_enemy(top_k=5)
        label = "Enemy's likely next 5 picks"
    else:
        results = session.suggest_for_me(top_k=5)
        label = "Our best 5 picks right now"

    print(f"\nBanned heroes: {', '.join(session.banned_heroes) or '-'}")
    print(f"My picks:    {', '.join([p for p in session.my_picks if p != 'NONE']) or '-'}")
    print(f"Enemy picks: {', '.join([e for e in session.enemy_picks if e != 'NONE']) or '-'}")

    print(f"\n{label}:")
    for i, r in enumerate(results, start=1):
        if isinstance(r, dict) and "hero" in r:
            print(f"{i:2}. {r['hero']:<15}{r.get('final', 0.0):.3f}")
        elif isinstance(r, dict):
            print(f"  {r.get('error')}")
        else:
            print(f"{i:2}. {r:<15}")