class CompositionMatcher:
    """
    Rule-based scoring layer using hero stats/roles instead of
    learned co-occurrence. Complements CatBoost, doesn't replace it.
    """

    def __init__(self, knowledge):
        self.knowledge = knowledge  # HeroKnowledge instance

    def role_balance_score(self, allies, candidate):
        hero = self.knowledge.heroes[candidate]
        ally_roles = [self.knowledge.heroes[a]["role"] for a in allies if a != "NONE"]

        score = 0
        if hero["role"] not in ally_roles:
            score += 0.05
        else:
            score -= 0.05

        avg_durability = self._avg(allies, "durability")
        if avg_durability < 40 and hero["durability"] > 60:
            score += 0.05
        return score
    
    def lane_balance_score(self, allies, candidate):
        hero = self.knowledge.heroes[candidate]
        candidate_lanes = set(
            x.lower() for x in hero.get("lanes", [])
        )
        ally_lanes = set()
        for a in allies:
            if a == "NONE":
                continue
            ally_lanes.update(
                x.lower()
                for x in self.knowledge.heroes[a].get("lanes", [])
            )
        overlap = candidate_lanes.intersection(ally_lanes)
        if overlap:
            return -0.05
        return 0.05
    
    def team_profile_score(self, allies, candidate):
        hero = self.knowledge.heroes[candidate]
        avg_offense = self._avg(allies, "offense")
        avg_control = self._avg(allies, "control")
        avg_support = self._avg(allies, "support")

        score = 0
        # team has no crowd control yet, reward a high-control pick
        if avg_control < 35 and hero["control"] > 60:
            score += 0.05
        # team is all utility, no one dealing damage
        if avg_offense < 35 and hero["offense"] > 60:
            score += 0.05
        # team already stacked on damage, nudge toward support/control instead
        if avg_offense > 65 and hero["offense"] > 65:
            score -= 0.03
        return score
    
    def stat_counter_score(self, enemies, candidate):
        hero = self.knowledge.heroes[candidate]
        score = 0
        for enemy in enemies:
            if enemy in hero["strong_against"]:
                score += hero["strong_against"][enemy] / 100
            if enemy in hero["weak_against"]:
                score += hero["weak_against"][enemy] / 100
        return score

    def meta_reliability_score(self, candidate):
        hero = self.knowledge.heroes[candidate]
        score = 0
        score += (hero["win_rate"] - 50) / 200
        score -= hero["ban_rate"] / 200
        score += min(hero["pick_rate"], 3) / 100   # mild trust bump for proven/contested picks, capped so outliers don't dominate
        return score

    def score(self, allies, enemies, candidate):
        return (
            self.role_balance_score(allies, candidate)
            + self.lane_balance_score(allies, candidate)
            + self.team_profile_score(allies, candidate)
            + self.stat_counter_score(enemies, candidate)
            + self.meta_reliability_score(candidate)
        )

    def _avg(self, heroes, stat):
        vals = [self.knowledge.heroes[h][stat] for h in heroes if h != "NONE"]
        return sum(vals) / len(vals) if vals else 50