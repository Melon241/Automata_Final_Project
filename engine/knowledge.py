import re
import pandas as pd

class HeroKnowledge:
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.heroes = {}
        for _, row in self.df.iterrows():
            self.heroes[row["hero"]] = {
                **row.to_dict(),

                "strong_against": self.parse_bonus(
                    row["strong_against"]
                ),

                "weak_against": self.parse_bonus(
                    row["weak_against"]
                ),

                "best_synergy": self.parse_bonus(
                    row["best_synergy"]
                ),

                "worst_synergy": self.parse_bonus(
                    row["worst_synergy"]
                ),
                "counter": self.parse_bonus(
                    row["counter_heroes"]
                ),
                "countered_by": self.parse_bonus(
                    row["dominated_by"]
                ),
                "lanes": self.parse_lanes(
                    row["lane"]
                )
            }
    
    def parse_lanes(self, text):
        if pd.isna(text):
            return []
        return [lane.strip() for lane in str(text).split(",") if lane.strip()]

    def parse_bonus(self, text):
        result = {}
        if pd.isna(text):
            return result
        matches = re.findall(
            r'([A-Za-z .\'-]+)\(\+?(-?\d+\.?\d*)%\)',
            str(text)
        )
        for hero, value in matches:
            result[hero.strip()] = float(value)

        return result