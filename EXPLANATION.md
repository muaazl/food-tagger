# PickMe Food SKU Tagger: System Explanation

This document provides a detailed explanation of how the PickMe Food SKU Tagger works, the models it uses, the logic behind its tagging, and how to improve its results.

---

## 1. Overview

The PickMe Food SKU Tagger is an automated system designed to categorize food items (SKUs) into three categories:
1.  **Basic Type (BT):** The primary category of the item (e.g., "Pizza", "Fruit Juice", "Savoury Bun").
2.  **Generic Keywords (GK):** A set of tags that describe the item more specifically (e.g., "Cheese", "Short Eats", "Vegetarian").
3.  **Region:** The culinary origin or style (e.g., "Italian", "Sri Lankan", "Indian").

The system uses a **hybrid approach**, combining **hardcoded rules** for high precision with **semantic AI (embeddings)** for flexibility and broad coverage.

---

## 2. Core Components

### A. Dictionaries (`data/`)
The system is "closed-loop," meaning it only suggests tags that exist in your provided CSV dictionaries:
- `dict_bt.csv`: Allowed Basic Types.
- `dict_gk.csv`: Allowed Generic Keywords.
- `dict_region.csv`: Allowed Regions.

### B. The Mapping Layer (`data/bt_gk_map.csv`)
This is the "brain" of the system. it maps every **Basic Type** to a specific list of **Generic Keywords**.
- **Example:** If an item is identified as a "Pizza" (BT), the system will *only* look for GK tags within the "Pizza" pool (e.g., "Italian", "Cheese", "Thin Crust"). It won't accidentally tag it with "Beverage" or "Bun".

---

## 3. How the Tagging Works (Step-by-Step)

### Step 1: Query Enrichment
The system doesn't just look at the SKU name. It combines the **Name**, **Description**, and **Seller Category** into a single string (a "query") to give the AI more context.

### Step 2: Region Detection (Rule-First)
- **Logic:** It checks for specific keywords in the name/description (e.g., "taco" -> Mexican).
- **Fallback:** If no keywords match, it checks the Seller Category. If all else fails, it defaults to "Sri Lankan".

### Step 3: Basic Type (BT) Detection (Rule + Semantic)
1.  **Rule Match:** It runs through `BT_KEYWORD_RULES` in `src/rules.py`. These are highly specific (e.g., "Fish Bun" is checked before the generic "Bun").
2.  **Semantic Match:** If no rules trigger, it uses the AI model to find the "closest" match in the `dict_bt.csv`.

### Step 4: Generic Keyword (GK) Tagging (Constrained Search)
This is the most complex part. Once the BT is known (e.g., "Rolls"), the system:
1.  **Loads the Pool:** It gets the list of allowed GKs for "Rolls" from the map.
2.  **Guaranteed Tags:** It automatically adds "umbrella" tags like "Short Eats" (defined in `src/rules.py`).
3.  **Intersection Match:** It looks for multi-word matches from the dictionary that appear exactly in the SKU name.
4.  **Semantic Search:** It uses the AI model to find other relevant tags within the allowed pool.
5.  **Specificity Filter:** It rejects tags if a key word (like "Chicken") is in the tag but *not* in the SKU name.

---

## 4. The AI Model: BAAI/bge-m3

The system uses a state-of-the-art embedding model called **BGE-M3**. This is the "brain" that allows the tagger to understand food concepts rather than just matching letters.

### 🧠 Behind the Scenes: How the AI "Thinks"

To explain this to a manager, you can use the **"GPS for Language"** analogy.

#### 1. Vector Embeddings (Turning Text into Coordinates)
The AI doesn't see words; it sees numbers. When the model processes a SKU like *"Iced Latte"*, it converts it into a **Vector**—a list of 1024 precise numbers.
Think of these numbers as a **GPS coordinate** in a massive, 1024-dimensional map of all human food concepts.

#### 2. The Semantic Vector Space (The "Food Map")
In this "Food Map":
-   **Nearby points** represent similar concepts. "Latte" will be physically very close to "Cappuccino" and "Coffee," but very far from "Pizza."
-   **Relationships** are preserved. The distance between "Chicken" and "Chicken Burger" is understood by the model as a "has-ingredient" or "type-of" relationship.

#### 3. Cosine Similarity (Measuring the Distance)
When the tagger runs, it calculates the "distance" between the coordinate of your **SKU** and the coordinates of every **Tag** in your dictionary.
-   If the coordinates are almost identical, the **Similarity Score** is high (e.g., 0.95).
-   If they are in completely different neighborhoods of the map, the score is low (e.g., 0.10).

#### 4. Why this is better than "Search" (Keyword Matching)
-   **Keyword Search:** If you search for "Cola" but the SKU says "Coke," a standard search fails because the letters don't match.
-   **AI Semantic Match:** The AI knows that "Coke" and "Cola" occupy the same spot on the map. It will suggest the "Soft Drink" tag even if the exact word isn't there.

#### 5. Performance & Privacy
-   **Local Execution:** Because we use the BGE-M3 model locally, the "coordinate calculation" happens on our own servers.
-   **Speed:** We use **Batching** and **Caching**. Once we calculate the coordinate for a tag in your dictionary, we save it (in the `cache/` folder) so we never have to calculate it again unless the dictionary changes.

---

## 5. Understanding Confidence & Status

Every tag is assigned a confidence score (0.0 to 1.0).

| Status | Confidence | Action |
| :--- | :--- | :--- |
| **AUTO** | **≥ 0.72** | **High Confidence.** These are usually 95%+ accurate. Can be uploaded without review. |
| **REVIEW** | **0.50 – 0.72** | **Medium Confidence.** Usually correct, but might have slight nuances. Human should skim. |
| **LOW** | **< 0.50** | **Low Confidence.** The system is "guessing" based on the best available matches. Requires manual tagging. |

---

## 6. How to Improve Results

If you notice the tagger is making mistakes or giving too many "LOW" results, here is how to fix it:

### A. Adjusting Thresholds (`src/config.py`)
-   **Too many wrong AUTO tags?** Raise `AUTO_THRESHOLD` to `0.75` or `0.80`.
-   **Too many items in LOW?** Lower `REVIEW_THRESHOLD` to `0.45`.
-   **Too many noisy GK tags?** Raise `GK_MIN_SCORE` or lower `GK_MAX_TAGS`.

### B. Updating the BT→GK Map (`data/bt_gk_map.csv`)
If a "Pizza" is missing a "Cheese" tag, ensure "Cheese" is in the `generic keywords` column for the "Pizza" row in this CSV.

### C. Adding Hardcoded Rules (`src/rules.py`)
Rules *always* beat the AI. If a specific item is always tagged wrongly:
1.  Add a new entry to `BT_KEYWORD_RULES` for BT issues.
2.  Add a keyword to `REGION_KEYWORD_RULES` for Region issues.
3.  Add a keyword to `GK_EXACT_BOOST_KEYWORDS` for GK issues.

### D. Cleaning Dictionaries
If the dictionary contains very similar terms (e.g., "Chicken Pizza" and "Chicken Pizzas"), the AI might get confused. Keep dictionaries clean and unique.

---

## 7. Developer & Advanced Features

-   **Caching:** The system saves dictionary embeddings in the `cache/` folder. This makes subsequent runs near-instant. If you change your dictionary, run with the `--refresh` flag.
-   **FastAPI Server:** The tool includes a `src/server.py` which allows it to be used as a web service, enabling integrations like the Google Sheets App Script (`apps_script.gs`).
