from engine.recommender import HeroRecommender

recommender = HeroRecommender(
    "model/hero_predictor.cbm",
    "scripts/hero_database.csv"
)

result = recommender.recommend(
    ["Ling", "Khufra"],
    top_k=10
)


for r in result:
    print(r)