# ─────────────────────────────────────────────────────────────
#  classifier.py  —  Zero-shot + Trained BT/Region Classifier
#
#  Replaces rules.py entirely.
#
#  How it works:
#    1. Each BT/Region class has a rich semantic description.
#    2. bge-m3 embeds those descriptions once at startup (cached).
#    3. For each SKU, cosine similarity picks the best class.
#    4. If data/training_data.csv exists, a LogisticRegression is
#       trained on top of bge-m3 embeddings — much more accurate.
#
#  To add a new BT:  add one entry to BT_DESCRIPTIONS below.
#  To add a new Region: add one entry to REGION_DESCRIPTIONS.
#  No code changes needed anywhere else.
# ─────────────────────────────────────────────────────────────

import os
import hashlib
import numpy as np
import joblib


# ── BT Semantic Descriptions ──────────────────────────────────
# Each value is a rich description with synonyms and representative items.
# bge-m3 uses these to do zero-shot classification via cosine similarity.

BT_DESCRIPTIONS: dict[str, str] = {

    # ── Beverages ──────────────────────────────────────────────
    "Iced Coffee":      "iced coffee, cold coffee drink, chilled coffee with ice, iced latte, coffee frappe",
    "Milkshake":        "milkshake, milk shake, blended milk drink with ice cream, thick shake",
    "Lassi":            "lassi, yogurt drink, Indian yogurt beverage, sweet lassi, mango lassi, salted lassi",
    "Fruit Juice":      "fresh fruit juice, lime juice, mango juice, orange juice, watermelon juice, pineapple juice, apple juice, guava juice, avocado juice, passion fruit juice, mixed fruit juice, squeezed fruit juice",
    "Juice":            "juice, fruit juice, any juice drink, bottled juice",
    "Mojito":           "mojito, mint lemonade, lime mint fizzy drink, virgin mojito",
    "Iced Milo":        "iced milo, cold milo, chilled chocolate malt drink, milo with ice, ice milo",
    "Falooda":          "falooda, faluda, rose milk drink with basil seeds and vermicelli, falooda ice cream",
    "Lime Soda":        "lime soda, fresh lime with soda water, sparkling lime drink, lime with soda",

    # ── Cakes ─────────────────────────────────────────────────
    "Cakes":            "cake, gateau, birthday cake, layer cake, sponge cake, cream cake, gateaux, loaf cake, celebration cake, fudge cake, forest gateau, ribbon cake, bento cake, butter cake, marble cake",
    "Cupcake":          "cupcake, cup cake, individual small cake with frosting, mini cake",
    "Eclair":           "eclair, choux pastry filled with cream and chocolate glaze",
    "Muffin":           "muffin, baked muffin with chocolate blueberry or fruit",
    "Doughnut":         "doughnut, donut, fried ring dough with sugar glaze or chocolate coating",
    "Cookie":           "cookie, biscuit, cookies, crispy baked sweet snack, butter cookie, chocolate cookie",
    "Swiss Roll":       "swiss roll, rolled sponge cake with cream or jam filling",
    "Brownie":          "brownie, chocolate brownie, dense fudgy chocolate square",
    "Mousse":           "mousse, chocolate mousse, airy whipped cream dessert",
    "Pudding":          "pudding, biscuit pudding, chocolate biscuit pudding, steamed pudding, chilled pudding",
    "Tart":             "tart, pastry tart shell with sweet or fruit filling, almond tart, pineapple tart",

    # ── Desserts ──────────────────────────────────────────────
    "Watalappam":       "watalappam, Sri Lankan jaggery coconut custard pudding, steamed coconut pudding",
    "Ice Cream":        "ice cream, soft serve ice cream, gelato, frozen dessert scoop",
    "Kulfi":            "kulfi, Indian frozen milk dessert, Indian ice cream on stick",
    "Curd":             "curd with honey, set curd, yogurt with honey, buffalo curd",
    "Fresh Fruits":     "fruit platter, fresh fruit salad, banana platter, mixed fresh fruits, cut fruits",
    "Fruit Salad":      "fruit salad, mixed fruit dessert with syrup or cream",

    # ── Short Eats / Savoury Pastry ───────────────────────────
    "Puff":             "puff pastry, savory puff, chicken puff, fish puff, egg puff, baked flaky pastry with filling",
    "Rolls":            "roll, spring roll, fish roll, chicken roll, chinese roll, vegetable roll, sausage roll, crispy fried roll",
    "Patty":            "patty, pastry patty, Sri Lankan flaky pastry with meat or vegetable filling",
    "Samosa":           "samosa, triangular fried pastry with spiced filling, corn samosa, chicken samosa",
    "Pie":              "pie, chicken pie, meat pie, baked pastry with filling",
    "Mini Hot Dog":     "hot dog, mini hot dog, sausage in a soft bun, frank in a bun",
    "Mini Submarine":   "submarine sandwich, sub roll, hoagie, mini sub",

    # ── Buns ──────────────────────────────────────────────────
    "Savoury Bun":      "savoury bun, fish bun, egg bun, chicken bun, meat bun, prawn bun, garlic bun, omelette bun",
    "Sweet Bun":        "sweet bun, cream bun, kimbula bun, jam bun, coconut bun, pineapple bun, coffee bun, chelsea bun, butter bun, tea bun",
    "Bun":              "dinner bun, hamburger bun, plain bun, soft bread bun",

    # ── Breads ────────────────────────────────────────────────
    "Bread":            "bread, white bread, brown bread, loaf, plain bread",
    "Sandwich Bread":   "sandwich bread, sliced bread, sliced white sandwich loaf",
    "Roast Bread":      "roast bread, toasted bread loaf",
    "Cheese and Onion Bread": "cheese and onion bread, flavored bread loaf with cheese and onion",
    "Baguette":         "baguette, French baguette, long crusty bread stick",

    # ── Pizza / Burger / Sandwiches ───────────────────────────
    "Pizza":            "pizza, thin crust pizza, deep dish pizza, pizza with toppings, pizza base",
    "Burger":           "burger, hamburger, chicken burger, beef burger, cheese burger, gourmet burger",
    "Sandwiches":       "sandwich, club sandwich, grilled sandwich, toasted sandwich",
    "Shawarma":         "shawarma, chicken shawarma, beef shawarma, Lebanese meat wrap",
    "Fries":            "fries, french fries, potato fries, wedges, crispy fries",

    # ── Rice Dishes ───────────────────────────────────────────
    "Biriyani":         "biryani, biriyani, spiced basmati rice with chicken mutton or seafood",
    "String Hopper Biriyani": "string hopper biryani, string hopper biriyani, idiyappam biryani",
    "Fried Rice":       "fried rice, wok fried rice, Chinese fried rice, egg fried rice",
    "Rice and Curry":   "rice and curry, mixed rice with curries, white rice with curry, meal plate",
    "Ghee Rice":        "ghee rice, saffron rice, aromatic basmati cooked with ghee",
    "Mandi Rice":       "mandi rice, mandhi, slow cooked lamb or chicken rice in clay pot",
    "Nasi Goreng":      "nasi goreng, Indonesian fried rice with kecap manis",
    "Mongolian Rice":   "Mongolian rice, stir fried rice Mongolian style",
    "Chop Suey Rice":   "chop suey rice, Chinese mixed vegetable fried rice with soy sauce",
    "Lamprais":         "lamprais, Dutch-Burgher Sri Lankan rice cooked in banana leaf",
    "Pulao":            "pulao, pilaf, spiced rice with whole spices and nuts",

    # ── Noodles / Pasta ───────────────────────────────────────
    "Noodles":          "noodles, meehoon, mee hoon, stir fried noodles, chow mein, hakka noodles",
    "Pasta":            "pasta, spaghetti, penne, macaroni, fettuccine, Italian pasta dish",

    # ── Kottu ────────────────────────────────────────────────
    "Kottu":            "kottu, chopped roti with vegetables egg and meat, Sri Lankan kottu roti",
    "String Hopper Kottu": "string hopper kottu, idiyappam kottu, string hopper chopped dish",

    # ── Indian / Sri Lankan Breads ────────────────────────────
    "Naan":             "naan, leavened Indian flatbread baked in tandoor oven",
    "Roti":             "roti, paratha, chapathi, parotta, chapati, poori, kulcha, flatbread",
    "Murtabak":         "murtabak, murthaba, stuffed paratha pan fried with egg and meat",
    "Kizhi Parotta":    "kizhi parotta, parotta steamed in banana leaf with curry",

    # ── Savoury Mains ────────────────────────────────────────
    "BBQ":              "bbq, mixed grill, barbecue, grilled meat platter, mixed grill platter",
    "Soup":             "soup, broth, clear soup, cream soup, rasam, lentil soup",
    "Salad":            "salad, garden salad, raita, raitha, green salad, coleslaw",
}


# ── Region Semantic Descriptions ──────────────────────────────

REGION_DESCRIPTIONS: dict[str, str] = {
    "Sri Lankan":       "kottu, hoppers, string hoppers, pol roti, watalappam, lamprais, rice and curry, devilled, pol sambol, kimbula, pittu, kiribath, kavum, kokis, falooda, faluda, yellow rice, red rice, roast paan, seeni sambol, lunu miris",
    "Italian":          "pizza, pasta, lasagna, risotto, tiramisu, gelato, carbonara, bruschetta, focaccia, calzone, penne, spaghetti, ciabatta, panini, gnocchi",
    "Japanese":         "sushi, ramen, udon, tempura, miso soup, matcha, teriyaki, edamame, yakitori, tonkatsu, gyoza, bento",
    "Thai":             "pad thai, tom kha, thai green curry, thai red curry, thai basil, massaman",
    "Korean":           "kimchi, bibimbap, bulgogi, tteok, kimbap, japchae, korean bbq",
    "North Indian":     "butter chicken, dal makhani, rajma, hyderabadi biryani, badam milk, chicken 65, gobi 65, mughlai",
    "South Indian":     "dosa, idli, sambar, chettinad, kerala curry, rasam, malabar, mandi, mandhi, alfaham, kizhi parotta, uttapam, varutha",
    "Indian":           "biryani, tandoori, paneer tikka, tikka masala, naan, kadai, palak, chana masala, pakoda, laccha paratha, murthaba, murtabak",
    "Mexican":          "taco, burrito, quesadilla, nachos, guacamole, fajita, enchilada, salsa",
    "Middle Eastern":   "shawarma, falafel, hummus, kofta, tabouleh, baba ganoush, sheek kebab, malay kebab",
    "Western":          "burger, french fries, waffle, hot dog, sandwich, club sandwich, milkshake",
    "Sri Lankan Chinese": "fried rice, chop suey, chopsuey, noodles stir fry",
    "Dutch":            "lamprais, Dutch Burgher rice in banana leaf",
    "Chinese":          "dim sum, wonton, dumplings, bao, peking duck, char siu",
}


# ── Dataset-specific Region Overrides ────────────────────────
# These are cases where food name alone is ambiguous but YOUR
# dataset consistently tags it a specific way.
# Much smaller than the old 486-line rules.py.

REGION_OVERRIDES: dict[str, str] = {
    # Sri Lankan dataset quirks
    "tom yum":      "Sri Lankan",   # Tagged Sri Lankan here, not Thai
    "brownie":      "Sri Lankan",   # Sri Lankan bakery item
    "bento cake":   "Sri Lankan",   # Bento = cake format, not Japanese
    "bento":        "Sri Lankan",
    # Unambiguous Western items
    "milkshake":    "Western",
    "milk shake":   "Western",
    "burger":       "Western",
    "french fries": "Western",
    "fries":        "Western",
    "waffle":       "Western",
    "hot dog":      "Western",
    # Unambiguous regional items
    "fried rice":   "Sri Lankan Chinese",
    "chop suey":    "Sri Lankan Chinese",
    "chopsuey":     "Sri Lankan Chinese",
    "lamprais":     "Dutch",
    "pizza":        "Italian",
    "pasta":        "Italian",
    "lasagna":      "Italian",
    "sushi":        "Japanese",
    "ramen":        "Japanese",
    "shawarma":     "Middle Eastern",
    "falafel":      "Middle Eastern",
    "kimchi":       "Korean",
    "bibimbap":     "Korean",
    "pad thai":     "Thai",
}


# ── BT → Guaranteed GK Umbrella Tags ─────────────────────────
# These are categorical/umbrella GK tags that CAN'T be found by
# semantic similarity alone (e.g. "Beverage", "Desserts", "Short Eats").
# Specific product GK tags (Chocolate Eclair, Lime Juice etc.) still
# come from the semantic GK search pipeline — unchanged.

BT_TO_GK_UMBRELLA: dict[str, list[str]] = {
    # ── Beverages ──────────────────────────────────────────────
    "Iced Coffee":      ["Iced Coffee", "Beverage", "Coffee"],
    "Milkshake":        ["Milkshake", "Beverage"],
    "Lassi":            ["Lassi", "Beverage"],
    "Fruit Juice":      ["Fresh Fruit Juice", "Fresh Juice", "Juice", "Beverage"],
    "Juice":            ["Juice", "Beverage"],
    "Mojito":           ["Mojito", "Beverage"],
    "Iced Milo":        ["Iced Milo", "Beverage"],
    "Falooda":          ["Falooda", "Beverage"],
    "Lime Soda":        ["Lime Soda", "Beverage"],

    # ── Cakes / Bakery Sweets ──────────────────────────────────
    "Cakes":            ["Cake", "Desserts"],
    "Cupcake":          ["Cupcake", "Desserts"],
    "Eclair":           ["Eclair", "Desserts"],
    "Muffin":           ["Muffin", "Desserts"],
    "Doughnut":         ["Doughnut", "Desserts"],
    "Cookie":           ["Cookie"],
    "Swiss Roll":       ["Swiss Roll", "Desserts"],
    "Brownie":          ["Brownie", "Desserts"],
    "Mousse":           ["Mousse", "Desserts"],
    "Pudding":          ["Pudding", "Desserts"],
    "Tart":             ["Tart", "Desserts"],

    # ── Desserts ──────────────────────────────────────────────
    "Watalappam":       ["Watalappam", "Desserts"],
    "Ice Cream":        ["Ice Cream", "Desserts"],
    "Kulfi":            ["Kulfi", "Ice Cream", "Desserts"],
    "Curd":             ["Curd"],
    "Fresh Fruits":     ["Fresh Fruits"],
    "Fruit Salad":      ["Fruit Salad", "Desserts"],

    # ── Short Eats ─────────────────────────────────────────────
    "Puff":             ["Short Eats"],
    "Rolls":            ["Rolls", "Short Eats"],
    "Patty":            ["Patty", "Patties", "Short Eats"],
    "Samosa":           ["Samosa", "Short Eats"],
    "Pie":              ["Pie", "Short Eats"],
    "Mini Hot Dog":     ["Mini Hot Dog", "Short Eats"],
    "Mini Submarine":   ["Mini Submarine"],

    # ── Buns / Bread / Bakery ──────────────────────────────────
    "Savoury Bun":      ["Bun", "Short Eats"],
    "Sweet Bun":        ["Bun", "Bakery"],
    "Bun":              ["Bun", "Bakery"],
    "Bread":            ["Bread", "Bakery"],
    "Sandwich Bread":   ["Sandwich Bread", "White Sandwich Bread", "Bakery"],
    "Roast Bread":      ["Bread", "Bakery"],
    "Cheese and Onion Bread": ["Bread", "Bakery"],
    "Baguette":         ["Baguette"],

    # ── Fast Food ─────────────────────────────────────────────
    "Pizza":            ["Pizza"],
    "Burger":           ["Burger"],
    "Sandwiches":       ["Sandwiches"],
    "Shawarma":         ["Shawarma"],
    "Fries":            ["Fries"],

    # ── Rice ──────────────────────────────────────────────────
    "Biriyani":             ["Biriyani"],
    "String Hopper Biriyani": ["String Hopper Biriyani", "Biriyani"],
    "Fried Rice":           ["Fried Rice"],
    "Rice and Curry":       ["Rice and Curry"],
    "Ghee Rice":            ["Ghee Rice", "Rice"],
    "Mandi Rice":           ["Mandi Rice", "Rice"],
    "Nasi Goreng":          ["Nasi Goreng"],
    "Mongolian Rice":       ["Mongolian Rice"],
    "Chop Suey Rice":       ["Chop Suey Fried Rice", "Fried Rice"],
    "Lamprais":             ["Lamprais"],
    "Pulao":                ["Pulao"],

    # ── Noodles / Pasta ───────────────────────────────────────
    "Noodles":          ["Noodles"],
    "Pasta":            ["Pasta"],

    # ── Kottu ─────────────────────────────────────────────────
    "Kottu":            ["Kottu"],
    "String Hopper Kottu": ["String Hopper Kottu", "Kottu"],

    # ── Flatbreads ────────────────────────────────────────────
    "Naan":             ["Naan"],
    "Roti":             ["Roti"],
    "Murtabak":         ["Roti"],
    "Kizhi Parotta":    ["Kizhi Parotta", "Roti"],

    # ── Savoury Mains ────────────────────────────────────────
    "BBQ":              ["BBQ"],
    "Soup":             ["Soup"],
    "Salad":            [],
}


# ─────────────────────────────────────────────────────────────
#  ZeroShotClassifier
# ─────────────────────────────────────────────────────────────

class ZeroShotClassifier:
    """
    Classifies SKU Basic Type and Region using bge-m3 embeddings.

    Modes (auto-selected at startup):
      • trained  — LogisticRegression on bge-m3 embeddings, trained from
                   data/training_data.csv.  Most accurate.
      • zero-shot— Cosine similarity to BT/Region description embeddings.
                   Works with zero labeled data.

    Region overrides (REGION_OVERRIDES) always run first to handle
    dataset-specific quirks that the model cannot know from food names alone.
    """

    _CACHE_BT     = "classifier_bt_descs"
    _CACHE_REGION = "classifier_region_descs"
    TRAINING_DATA = "data/training_data.csv"

    def __init__(self, model, cache_dir: str = "cache"):
        self.model     = model
        self.cache_dir = cache_dir
        self._trained  = False

        # Embed BT descriptions
        self.bt_labels = list(BT_DESCRIPTIONS.keys())
        self.bt_embs   = self._embed_cached(
            list(BT_DESCRIPTIONS.values()), self._CACHE_BT
        )

        # Embed Region descriptions
        self.region_labels = list(REGION_DESCRIPTIONS.keys())
        self.region_embs   = self._embed_cached(
            list(REGION_DESCRIPTIONS.values()), self._CACHE_REGION
        )

        # Attempt to train sklearn classifiers if labeled data exists
        self._try_train()

    # ── Internal helpers ──────────────────────────────────────

    def _embed_cached(self, texts: list[str], cache_key: str) -> np.ndarray:
        """Embed a list of texts with disk caching."""
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        fingerprint = hashlib.md5("|".join(texts).encode()).hexdigest()

        if os.path.exists(cache_file):
            try:
                cached = joblib.load(cache_file)
                if cached.get("fingerprint") == fingerprint:
                    return cached["embeddings"]
            except Exception:
                pass

        embs = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        joblib.dump({"fingerprint": fingerprint, "embeddings": embs}, cache_file)
        return embs

    def _try_train(self):
        """
        If data/training_data.csv exists, train LogisticRegression classifiers
        for BT and Region on top of bge-m3 embeddings.

        Required CSV columns:  Name, basictype, region
        Optional CSV columns:  Description, Category
        """
        if not os.path.exists(self.TRAINING_DATA):
            print("  [Classifier] No training_data.csv found — using zero-shot mode")
            return

        try:
            import pandas as pd
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import LabelEncoder

            # Fingerprint based on file mod time and size
            stat = os.stat(self.TRAINING_DATA)
            fingerprint = f"{stat.st_mtime}_{stat.st_size}"
            cache_file = os.path.join(self.cache_dir, "classifier_sklearn_v2.pkl")

            if os.path.exists(cache_file):
                try:
                    cached = joblib.load(cache_file)
                    if cached.get("fingerprint") == fingerprint:
                        self._bt_enc = cached["bt_enc"]
                        self._bt_clf = cached["bt_clf"]
                        self._region_enc = cached["region_enc"]
                        self._region_clf = cached["region_clf"]
                        self._trained = True
                        print(f"  [Classifier] ✓ Loaded trained model from cache (v2)")
                        return
                except Exception:
                    pass

            df = pd.read_csv(self.TRAINING_DATA, dtype=str).fillna("")

            # Validate columns
            missing = {"Name", "basictype", "region"} - set(df.columns)
            if missing:
                print(f"  ⚠ training_data.csv missing columns: {missing} — using zero-shot")
                return

            # Drop rows with no BT or Region label
            df = df[df["basictype"].str.strip() != ""]
            df = df[df["region"].str.strip() != ""]

            if len(df) < 10:
                print(f"  ⚠ Only {len(df)} labeled rows — need ≥10. Using zero-shot.")
                return

            # Build query strings (strictly Name only)
            queries = []
            for _, row in df.iterrows():
                # We intentionally drop Description and Category to prevent the model
                # from overfitting to marketing adjectives (e.g. "Crispy", "Smooth")
                name_part = str(row.get("Name", "")).strip()
                queries.append(name_part)

            print(f"  [Classifier] Training on {len(df)} labeled SKUs (Name only)...")
            X = self.model.encode(
                queries,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )

            # ── BT classifier ──────────────────────────────────
            bt_raw = df["basictype"].str.strip().tolist()
            self._bt_enc = LabelEncoder().fit(bt_raw)
            y_bt = self._bt_enc.transform(bt_raw)
            self._bt_clf = LogisticRegression(
                max_iter=1000, C=5.0, class_weight="balanced"
            ).fit(X, y_bt)

            # ── Region classifier ──────────────────────────────
            region_raw = df["region"].str.strip().tolist()
            self._region_enc = LabelEncoder().fit(region_raw)
            y_region = self._region_enc.transform(region_raw)
            self._region_clf = LogisticRegression(
                max_iter=1000, C=5.0, class_weight="balanced"
            ).fit(X, y_region)

            n_bt     = len(set(bt_raw))
            n_region = len(set(region_raw))
            self._trained = True
            print(
                f"  [Classifier] ✓ Trained — "
                f"{len(df)} examples | {n_bt} BT classes | {n_region} Region classes"
            )

            # Save to cache
            os.makedirs(self.cache_dir, exist_ok=True)
            joblib.dump({
                "fingerprint": fingerprint,
                "bt_enc": self._bt_enc,
                "bt_clf": self._bt_clf,
                "region_enc": self._region_enc,
                "region_clf": self._region_clf
            }, cache_file)

        except Exception as e:
            print(f"  ⚠ Classifier training failed: {e} — using zero-shot")

    @staticmethod
    def _build_query(name: str, description: str = "", category: str = "") -> str:
        # Strictly use Name to prevent overfitting to adjectives in descriptions or categories
        return name.strip()

    # ── Public API ────────────────────────────────────────────

    def predict_bt(self, name: str, description: str = "") -> tuple[str, float, str]:
        """
        Returns (bt_label, confidence, source).
        source is one of: 'trained', 'zero-shot'
        """
        query = self._build_query(name, description)
        vec   = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )

        if self._trained:
            proba = self._bt_clf.predict_proba(vec)[0]
            best  = int(np.argmax(proba))
            return self._bt_enc.classes_[best], float(proba[best]), "trained"

        # Zero-shot: cosine similarity to BT description embeddings
        scores = (vec @ self.bt_embs.T)[0]
        best   = int(np.argmax(scores))
        return self.bt_labels[best], float(scores[best]), "zero-shot"

    def predict_region(
        self, name: str, description: str = "", category: str = ""
    ) -> tuple[str, float, str]:
        """
        Returns (region_label, confidence, source).
        source is one of: 'override', 'trained', 'zero-shot'
        Checks REGION_OVERRIDES first — these are dataset-specific rules
        that the model cannot infer from food names alone.
        """
        text = (name + " " + description).lower().strip()

        # Override check (O(n), n ≈ 20 — negligible cost)
        for trigger, region in REGION_OVERRIDES.items():
            if trigger in text:
                return region, 1.0, "override"

        query = self._build_query(name, description, category)
        vec   = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )

        if self._trained:
            proba = self._region_clf.predict_proba(vec)[0]
            best  = int(np.argmax(proba))
            return self._region_enc.classes_[best], float(proba[best]), "trained"

        # Zero-shot
        scores = (vec @ self.region_embs.T)[0]
        best   = int(np.argmax(scores))
        return self.region_labels[best], float(scores[best]), "zero-shot"

    def get_guaranteed_gk(self, bt: str) -> list[str]:
        """
        Return umbrella GK tags for a BT.
        e.g. bt='Iced Coffee' → ['Iced Coffee', 'Beverage', 'Coffee']
        These are tags the semantic GK search cannot reliably find on its own.
        """
        return BT_TO_GK_UMBRELLA.get(bt, [])
