import pandas as pd

df = pd.read_csv("output/barista_retagged.csv")

check_rows = [
    "Smoked Pepper Beef Sandwich",
    "Chicken Tikka Sandwich",
    "Honey Roasted Chicken Sandwich",
    "Smoked Chicken Sandwich",
    "Tuna & Cucumber Sandwich",
    "Chicken Ham & Cheese Sandwich",
    "Egg Salad Sandwich",
    "Paneer Sandwich",
    "Smoked Pepper Beef Bagel",
    "Smoked Pepper Beef",
    "Creamy Prawn",
    "Creamy Prawn Bagel",
]

cols = ["Name", "Generic keywords", "suggested_gk"]
result = df[df["Name"].isin(check_rows)][cols]

for _, row in result.iterrows():
    name = row["Name"]
    old  = row["Generic keywords"]
    new  = row["suggested_gk"]
    print(f"SKU : {name}")
    print(f"  OLD : {old}")
    print(f"  NEW : {new}")
    print()
