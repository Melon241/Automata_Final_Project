class DraftSession:
    MAX_TEAM_SIZE = 5

    def __init__(self, recommender):
        self.recommender = recommender
        self.knowledge = recommender.knowledge
        self.my_picks = []
        self.enemy_picks = []
        self.my_lanes = {}     # lane (lowercase) -> hero
        self.enemy_lanes = {}  # lane (lowercase) -> hero
        self.my_bans = []      # heroes my team banned
        self.enemy_bans = []   # heroes the enemy team banned

    @property
    def banned_heroes(self):
        """
        Heroes unavailable to pick this draft. Both teams ban
        independently and can end up banning the same hero, so this is a
        de-duplicated union of both sides' ban lists rather than a single
        shared list.
        """
        seen = []
        for hero in self.my_bans + self.enemy_bans:
            if hero not in seen:
                seen.append(hero)
        return seen

    def suggest_for_me(self, top_k=5):
        return self.recommender.recommend(
            allies=self.my_picks, enemies=self.enemy_picks, top_k=top_k,
            taken_lanes=set(self.my_lanes.keys()),
            banned=self.banned_heroes,
        )

    def suggest_for_enemy(self, top_k=5):
        return self.recommender.recommend(
            allies=self.enemy_picks, enemies=self.my_picks, top_k=top_k,
            taken_lanes=set(self.enemy_lanes.keys()),
            banned=self.banned_heroes,
        )

    def add_ban(self, hero, side):
        """
        Ban a hero on behalf of one side ("me" or "enemy"). Both sides
        can ban the same hero independently -- that's still just one ban
        on that hero as far as pick eligibility goes, so it's only
        rejected if the SAME side tries to ban it twice.
        """
        if side not in ("me", "enemy"):
            return {"success": False, "error": f"Unknown side: {side}"}

        if hero not in self.knowledge.heroes:
            return {"success": False, "error": f"Unknown hero: {hero}"}

        bans = self.my_bans if side == "me" else self.enemy_bans

        if hero in bans:
            return {"success": False, "error": f"{hero} has already been banned by {side}."}

        if hero in self.my_picks or hero in self.enemy_picks:
            return {"success": False, "error": f"{hero} has already been picked and cannot be banned."}

        bans.append(hero)
        return {"success": True}

    def _validate_pick(self, hero, lane, picks, lanes_taken):
        if len(picks) >= self.MAX_TEAM_SIZE:
            return f"This team already has {self.MAX_TEAM_SIZE} heroes picked."

        if hero not in self.knowledge.heroes:
            return f"Unknown hero: {hero}"

        if hero in self.banned_heroes:
            return f"{hero} is banned and cannot be picked."

        if hero in picks:
            return f"{hero} has already been picked on this team."

        hero_lanes = self.knowledge.heroes[hero].get("lanes", [])
        hero_lanes_lower = [l.lower() for l in hero_lanes]
        lane_norm = lane.strip().lower()

        if lane_norm not in hero_lanes_lower:
            available = ", ".join(hero_lanes) if hero_lanes else "none listed"
            return f"{hero} doesn't play {lane}. Available lane(s) for {hero}: {available}"

        if lane_norm in lanes_taken:
            return f"{lane.strip().title()} lane is already taken by {lanes_taken[lane_norm]} on this team."

        return None

    def add_my_pick(self, hero, lane):
        error = self._validate_pick(hero, lane, self.my_picks, self.my_lanes)
        if error:
            return {"success": False, "error": error}

        self.my_picks.append(hero)
        self.my_lanes[lane.strip().lower()] = hero
        return {"success": True}

    def add_enemy_pick(self, hero, lane):
        error = self._validate_pick(hero, lane, self.enemy_picks, self.enemy_lanes)
        if error:
            return {"success": False, "error": error}

        self.enemy_picks.append(hero)
        self.enemy_lanes[lane.strip().lower()] = hero
        return {"success": True}