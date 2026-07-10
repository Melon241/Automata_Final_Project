import pandas as pd
from catboost import CatBoostClassifier

from engine.knowledge import HeroKnowledge
from engine.matching import CompositionMatcher


class HeroRecommender:

    def __init__(self, model_path, hero_csv):
        self.model = CatBoostClassifier()
        self.model.load_model(model_path)

        self.knowledge = HeroKnowledge(hero_csv)
        self.matcher = CompositionMatcher(self.knowledge)

        self.hero_names = list(self.knowledge.heroes.keys())

    def build_feature(self, allies, enemies, candidate):
        allies = (allies + ["NONE"] * 5)[:5]
        enemies = (enemies + ["NONE"] * 5)[:5]
        row = {}
        for i in range(5):
            row[f"ally_{i+1}"] = allies[i]
            row[f"enemy_{i+1}"] = enemies[i]
        row["candidate_hero"] = candidate
        return pd.DataFrame([row])

    def catboost_score(self, allies, enemies, candidate):
        sample = self.build_feature(allies, enemies, candidate)
        return self.model.predict_proba(sample)[0][1]

    def knowledge_score(self, allies, enemies, candidate):
        hero = self.knowledge.heroes[candidate]
        score = hero["meta_score"] / 1000
        for ally in allies:
            if ally == "NONE":
                continue
            score += hero["best_synergy"].get(ally, 0) / 100
            score += hero["worst_synergy"].get(ally, 0) / 100
        for enemy in enemies:
            if enemy == "NONE":
                continue
            score += hero["counter"].get(enemy, 0) / 100
            score += hero["countered_by"].get(enemy, 0) / 100
        return score

    def recommend(self, allies, enemies, top_k=5,
                  w_model=0.35, w_knowledge=0.65, w_composition=0.75,
                  for_enemy=False, taken_lanes=None, banned=None):
        if len([a for a in allies if a != "NONE"]) >= 5:
            return []


        # Validate hero names
        invalid_allies = [
            h for h in allies 
            if h != "NONE" and h not in self.knowledge.heroes
        ]

        invalid_enemies = [
            h for h in enemies 
            if h != "NONE" and h not in self.knowledge.heroes
        ]

        if invalid_allies:
            return {
                "error": f"Unknown ally heroes: {invalid_allies}"
            }

        if invalid_enemies:
            return {
                "error": f"Unknown enemy heroes: {invalid_enemies}"
            }

        banned_list = list(banned) if banned else []
        invalid_banned = [
            h for h in banned_list if h not in self.knowledge.heroes
        ]
        if invalid_banned:
            return {
                "error": f"Unknown banned heroes: {invalid_banned}"
            }

        real_allies = [a for a in allies if a != "NONE"]
        real_enemies = [e for e in enemies if e != "NONE"]

        if taken_lanes is not None:
            taken_lanes = set(lane.lower() for lane in taken_lanes)
        else:
            # Fallback for callers that don't track per-pick lane
            # assignments explicitly. This is less accurate (can over-count
            # lanes for flex heroes) and is only used if the caller didn't
            # supply the real per-pick lane assignments.
            lane_checking_team = real_enemies if for_enemy else real_allies
            taken_lanes = set()
            for hero in lane_checking_team:
                hero_data = self.knowledge.heroes.get(hero, {})
                for lane in hero_data.get("lanes", []):
                    taken_lanes.add(lane.lower())

        # Pool of heroes already out of the draft: picked by either side or banned
        banned_set = set(banned_list)
        picked = set(real_allies) | set(real_enemies) | banned_set
        candidates = [h for h in self.hero_names if h not in picked]

        raw = []

        for hero in candidates:
            hero_data = self.knowledge.heroes[hero]

            candidate_lanes = [
                x.lower()
                for x in hero_data.get("lanes", [])
            ]
            
            if candidate_lanes and all(lane in taken_lanes for lane in candidate_lanes):
                continue

            # 3. Compute Scores using the exact, un-flipped team perspectives
            # CatBoost and Matcher handle team contexts internally.
            if for_enemy:
                # Evaluating from the enemy's shoes: 
                # Their "allies" are the enemies list, their "enemies" are your allies list.
                m_score = self.catboost_score(enemies, allies, hero)
                k_score = self.knowledge_score(real_enemies, real_allies, hero)
                c_score = self.matcher.score(real_enemies, real_allies, hero)
            else:
                # Evaluating for your own team:
                m_score = self.catboost_score(allies, enemies, hero)
                k_score = self.knowledge_score(real_allies, real_enemies, hero)
                c_score = self.matcher.score(real_allies, real_enemies, hero)

            raw.append({
                "hero": hero,
                "model": m_score,
                "knowledge": k_score,
                "composition": c_score,
            })

        if not raw:
            return []

        # 4. Standard Normalize & Rank
        def normalize(key):
            vals = [r[key] for r in raw]
            lo, hi = min(vals), max(vals)
            span = hi - lo if hi > lo else 1e-9
            for r in raw:
                r[f"{key}_norm"] = (r[key] - lo) / span

        normalize("model")
        normalize("knowledge")
        normalize("composition")

        for r in raw:
            r["final"] = (
                w_model * r["model_norm"]
                + w_knowledge * r["knowledge_norm"]
                + w_composition * r["composition_norm"]
            )

        raw.sort(key=lambda x: x["final"], reverse=True)
        return raw[:top_k]