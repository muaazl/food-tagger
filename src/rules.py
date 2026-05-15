# ─────────────────────────────────────────────────────────────
#  rules.py  —  Rule-based matching for Region, BT, and GK boosts
# ─────────────────────────────────────────────────────────────

# ── Region keyword rules ─────────────────────────────────────
# Checked top-to-bottom against lowercased SKU name. First match wins.
REGION_KEYWORD_RULES: list[tuple[str, list[str]]] = [
    ("Italian", [
        "pizza", "pasta", "lasagna", "lasagne", "risotto", "carbonara",
        "bruschetta", "tiramisu", "gelato", "calzone", "focaccia",
        "penne", "fettuccine", "spaghetti", "gnocchi", "ciabatta", "panini",
    ]),
    ("Japanese", [
        "sushi", "ramen", "udon", "tempura", "miso", "matcha",
        "teriyaki", "edamame", "yakitori", "tonkatsu", "gyoza", "bento",
    ]),
    ("Thai", [
        "pad thai", "tom yum", "tom kha", "satay",
        "thai green curry", "thai red curry", "thai basil",
    ]),
    ("Korean", [
        "kimchi", "bibimbap", "bulgogi", "tteok", "kimbap", "japchae",
    ]),
    ("Indian", [
        "tandoori", "paneer", "tikka masala", "biryani", "biriyani",
        "naan", "dal makhani", "rajma", "kadai", "saag", "palak",
        "chana masala",
    ]),
    ("Mexican", [
        "taco", "burrito", "quesadilla", "enchilada", "nachos",
        "guacamole", "fajita",
    ]),
    ("Middle Eastern", [
        "shawarma", "falafel", "hummus", "kebab", "kofta",
        "tabouleh", "baba ganoush",
    ]),
    # Sri Lankan Chinese — only clear fusion dishes, not "devilled" alone
    # (devilled is a Sri Lankan-Chinese cooking style but applies to many
    #  local items like puffs, roti, etc. that are still "Sri Lankan")
    ("Sri Lankan Chinese", [
        "chop suey", "chinese roll",
    ]),
    ("Sri Lankan", [
        "pol sambol", "seeni sambol", "lunu miris",
        "kimbula", "string hoppers", "pol roti", "paan",
        "kurakkan", "pani pol", "watalappan", "kavum", "kokis",
        "aggala", "kiribath", "lamprais", "faluda", "falooda",
        "pittu", "hoppers", "kottu", "rice and curry", "yellow rice",
        "red rice", "roast paan", "pol pani", "devilled",
    ]),
]

CATEGORY_REGION_MAP: dict[str, str] = {
    "PIZZA":          "Italian",
    "PASTA":          "Italian",
    "SUSHI":          "Japanese",
    "JAPANESE":       "Japanese",
    "INDIAN":         "Indian",
    "THAI":           "Thai",
    "KOREAN":         "Korean",
    "MEXICAN":        "Mexican",
    "CHINESE":        "Chinese",
    "MIDDLE EASTERN": "Middle Eastern",
    "SHAWARMA":       "Middle Eastern",
}

DEFAULT_REGION = "Sri Lankan"


def detect_region(sku_name: str, description: str = "", category: str = "") -> tuple[str, str]:
    search_text    = (sku_name + " " + description).lower().strip()
    category_upper = str(category).upper().strip()

    if category_upper in CATEGORY_REGION_MAP:
        return CATEGORY_REGION_MAP[category_upper], "category"

    for region, keywords in REGION_KEYWORD_RULES:
        for kw in keywords:
            if kw in search_text:
                return region, "keyword"

    return DEFAULT_REGION, "default"


# ── BT keyword rules ─────────────────────────────────────────
# Each entry: (bt_value, trigger_phrases, exclude_phrases)
# Checked top-to-bottom. First match wins.
# Rules are ordered specific → generic within each food group.

BT_KEYWORD_RULES: list[tuple[str, list[str], list[str]]] = [

    # ── Buns: savoury/sweet variants BEFORE generic bun ──────
    ("Savoury Bun", [
        "egg bun", "fish bun", "chicken bun", "omelette bun",
        "garlic bun", "fish finger bun", "sausage bun", "beef bun",
        "prawn bun", "meat bun", "savoury bun",
    ], []),
    ("Sweet Bun", [
        "kimbula bun", "cream bun", "tea bun", "jam bun",
        "coconut bun", "pineapple bun", "chelsea bun", "butter bun",
        "sweet bun", "coffee bun",
    ], []),
    # Generic bun (dinner, hamburger, hot dog bun, etc.)
    ("Bun", ["dinner bun", "hamburger bun", "hot dog bun", "plain bun", "bun"],
     # exclude all the specific bun types already handled above
     ["egg bun", "fish bun", "chicken bun", "omelette bun", "garlic bun",
      "fish finger bun", "sausage bun", "beef bun", "prawn bun", "meat bun",
      "savoury bun", "kimbula bun", "cream bun", "tea bun", "jam bun",
      "coconut bun", "pineapple bun", "chelsea bun", "butter bun",
      "sweet bun", "coffee bun"]),

    # ── Rolls ─────────────────────────────────────────────────
    ("Rolls", [
        "fish roll", "egg roll", "chicken roll", "sausage roll",
        "spring roll", "vegetable roll", "beef roll",
    ], []),

    # ── Puff ──────────────────────────────────────────────────
    ("Puff", ["puff"], []),

    # ── Patty ─────────────────────────────────────────────────
    ("Patty", ["patty"], []),

    # ── Samosa ────────────────────────────────────────────────
    ("Samosa", ["samosa"], []),

    # ── Hot dog: ALL hot dogs → Mini Hot Dog (business rule) ──
    ("Mini Hot Dog", ["hot dog"], []),

    # ── Submarine: ALL submarines → Mini Submarine (business rule) ──
    ("Mini Submarine", ["submarine"], []),

    # ── Baguette ──────────────────────────────────────────────
    ("Baguette", ["baguette"], []),

    # ── Pizza ─────────────────────────────────────────────────
    ("Pizza", ["pizza"], []),

    # ── Sandwiches: only plain "sandwich", not "sandwich bread" ──
    ("Sandwich Bread", ["sandwich bread"], []),
    ("Sandwiches", ["sandwich"], ["sandwich bread"]),

    # ── Bread: specific named types BEFORE generic bread ──────
    # (only types that are their own BT; Kurakkan/Multigrain/French
    #  are GK-level specifics, BT is just "Bread" for those)
    ("Cheese and Onion Bread", ["cheese & onion bread", "cheese and onion bread"], []),
    ("Roast Bread", ["roast bread"], []),
    # Generic bread — catches everything else with "bread" in the name
    ("Bread", ["bread"], []),

    # ── Doughnut ──────────────────────────────────────────────
    ("Doughnut", ["doughnut", "donut"], []),

    # ── Muffin ────────────────────────────────────────────────
    ("Muffin", ["muffin"], []),

    # ── Pancake ───────────────────────────────────────────────
    ("Pancake", ["pancake"], []),

    # ── Pie ───────────────────────────────────────────────────
    ("Pie", ["pie"], []),

    # ── Juices: specific type BEFORE generic ──────────────────
    ("Fruit Juice", [
        "lime juice", "mango juice", "watermelon juice", "orange juice",
        "pineapple juice", "avocado juice", "passion fruit juice",
        "apple juice", "guava juice", "papaya juice", "ambarella juice",
        "nelli juice", "beli juice", "narang juice", "dodang juice",
        "soursop juice", "melon juice", "fruit juice",
    ], []),
    ("Juice", ["juice"], []),

    # ── Coffee / Tea ──────────────────────────────────────────
    ("Iced Coffee", ["iced coffee"], []),

    # ── Falooda ───────────────────────────────────────────────
    ("Falooda", ["faluda", "falooda"], []),
]


def detect_bt(sku_name: str, description: str = "") -> tuple[str, str]:
    """
    Returns (bt_value, 'keyword') if a rule matches, else ('', '').
    Caller falls back to semantic similarity on empty return.
    """
    search_text = (sku_name + " " + description).lower().strip()

    for bt_value, triggers, excludes in BT_KEYWORD_RULES:
        if any(ex in search_text for ex in excludes):
            continue
        if any(tr in search_text for tr in triggers):
            return bt_value, "keyword"

    return "", ""


# ── BT → guaranteed GK tags ──────────────────────────────────
# Once BT is known, these umbrella/category tags are always correct.
# Semantic matching misses these because category words like "Bakery"
# or "Short Eats" don't appear in product names.

BT_TO_GK_TAGS: dict[str, list[str]] = {
    # Validated against real tagged data — only include tags confirmed
    # to appear in the correct GK for that BT category.
    "Pizza":                  ["Pizza"],
    "Rolls":                  ["Rolls", "Short Eats"],
    "Puff":                   ["Short Eats"],
    "Patty":                  ["Patty", "Patties", "Short Eats"],
    "Samosa":                 ["Samosa", "Short Eats"],
    "Mini Hot Dog":           ["Mini Hot Dog", "Short Eats"],
    "Baguette":               ["Baguette"],
    "Sandwich Bread":         ["Sandwich Bread", "White Sandwich Bread", "Bakery"],
    "Savoury Bun":            ["Bun", "Short Eats"],       # Bakery NOT used for savoury buns
    "Sweet Bun":              ["Bun", "Bakery"],
    "Bun":                    ["Bun", "Bakery"],
    "Bread":                  ["Bread", "Bakery"],
    "Cheese and Onion Bread": ["Bread", "Bakery"],
    "Roast Bread":            [],                           # Bakery NOT tagged for roast bread
    "Doughnut":               ["Doughnut", "Desserts"],
    "Muffin":                 ["Muffin", "Desserts"],
    "Pancake":                [],                           # Desserts NOT tagged for pancakes
    "Pie":                    ["Pie", "Short Eats"],
    "Mini Submarine":         ["Mini Submarine"],           # Short Eats NOT tagged for submarines
    # Fresh Fruit Juice (not Fruit Juice) is the correct umbrella GK tag
    "Fruit Juice":            ["Fresh Fruit Juice", "Fresh Juice", "Juice", "Beverage"],
    "Juice":                  ["Juice", "Beverage"],
    "Iced Coffee":            ["Iced Coffee", "Beverage"],
    "Falooda":                ["Falooda", "Beverage"],
}


def get_guaranteed_gk_from_bt(bt: str) -> list[str]:
    """Return the guaranteed GK tags for a given BT. Returns [] if none defined."""
    return BT_TO_GK_TAGS.get(bt, [])


# ── GK exact boost from name ──────────────────────────────────
# Tags that are guaranteed correct if the keyword appears in the SKU name.
GK_EXACT_BOOST_KEYWORDS: list[tuple[str, str]] = [
    ("seafood",    "Seafood"),
    ("avurudu",    "Avurudu"),
    ("pani pol",   "Avurudu"),    # Pani Pol Pancake is an Avurudu item
    ("set menu",   "Set Menu"),
    ("combo",      "Combo"),
]


def boost_gk_from_name(sku_name: str, description: str = "", category: str = "") -> list[str]:
    search_text = (sku_name + " " + description + " " + category).lower()
    return [tag for kw, tag in GK_EXACT_BOOST_KEYWORDS if kw in search_text]
