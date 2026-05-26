# PickMe Food SKU Tagger: Technical & Operational Deep Dive

This document provides a comprehensive explanation of how the PickMe Food SKU Tagger works, designed for both technical teams and management.

---

## 1. High-Level Overview

The **PickMe Food SKU Tagger** is an automated system that categorizes food items (SKUs) into three categories: **Basic Type (BT)**, **Generic Keywords (GK)**, and **Region**.

Unlike simple keyword matching, this system uses **State-of-the-Art Artificial Intelligence** to understand the *meaning* of food names. This allows it to correctly tag "Iced Latte" as a "Coffee" and "Beverage" even if those exact words aren't in the title.

### Key Components:
1.  **AI Embedding Model (BGE-M3):** The "brain" that understands language.
2.  **Classifier:** Determines the main category (BT) and Region.
3.  **Semantic Matcher:** Finds specific descriptive tags (GK).
4.  **Google Sheets Integration:** A user-friendly interface for operations.

---

## 2. The AI "Brain": BGE-M3 & Semantic Embeddings

The core of this system is a model called **BGE-M3**. Think of this as a **"GPS for Language."**

### How Embeddings Work:
-   In a standard search, a computer looks for exact letters (e.g., "Burger"). If you search for "Beef Patty in a Bun," it might fail.
-   With **Embeddings**, the AI converts every piece of text into a long list of numbers (a "vector"). These numbers represent a location in a massive, multi-dimensional space.
-   **Semantic Similarity:** In this space, words with similar meanings are placed close together. "Burger," "Cheeseburger," and "Whopper" all end up in the same "neighborhood," even though they are spelled differently.
-   The system calculates the "distance" (Cosine Similarity) between an SKU (e.g., "Spicy Zinger") and potential tags (e.g., "Burger"). If they are close enough, it applies the tag.

---

## 3. The Classification Pipeline

The system follows a specific sequence to ensure high accuracy:

### Step 1: Basic Type (BT) & Region Detection
The `ZeroShotClassifier` handles this. It has two modes:
*   **Zero-Shot Mode:** The AI compares the SKU name against rich descriptions of every BT. For example, the description for "Milkshake" includes "blended milk drink, thick shake, ice cream drink." The AI picks the description that best "locates" the SKU.
*   **Trained Mode (Advanced):** If you provide a `training_data.csv` with examples of correctly tagged SKUs, the system automatically trains a custom **Logistic Regression** model. This "fine-tunes" the AI to your specific dataset's quirks, significantly boosting accuracy.
*   **Hard Overrides:** We include a small list of "unbreakable rules" for specific cases (e.g., "Bento Cake" is always "Sri Lankan" in our context, even though "Bento" is a Japanese word).

### Step 2: Generic Keyword (GK) Matching
This is the most complex part, using a three-layer approach:
1.  **Guaranteed Tags:** Based on the BT found in Step 1. If an item is an "Iced Coffee," it *must* be a "Beverage" and "Coffee."
2.  **Keyword Intersection:** The system looks for any words in your GK dictionary that literally appear in the SKU name (e.g., "Mango" in "Fresh Mango Juice").
3.  **Semantic Search:** The AI searches the GK dictionary for items that are semantically similar to the SKU.
    *   **BT-Constrained Pools:** To prevent "hallucinations" (e.g., tagging "Orange Juice" with "Orange Cake"), the system uses a map (`bt_gk_map.csv`) to limit the search. If the item is a "Juice," it only looks for juice-related keywords.

---

## 4. Confidence & Status (AUTO vs. REVIEW)

Every prediction comes with a **Confidence Score (0.0 to 1.0)**.
*   **AUTO (≥ 0.72):** The AI is very certain. These can be uploaded directly to the portal.
*   **REVIEW (0.50 - 0.72):** The AI is likely correct but wants a human to double-check.
*   **LOW (< 0.50):** The AI is guessing. Human intervention is required.

---

## 5. How to Improve Results

To get better results over time, managers can focus on three areas:

1.  **Training Data:** The single best way to improve is to add more examples to `data/training_data.csv`. The more "correct" examples the AI sees, the smarter it becomes.
2.  **Dictionary Quality:** Ensure `dict_bt.csv`, `dict_gk.csv`, and `dict_region.csv` are clean and comprehensive.
3.  **Mapping Refinement:** Update `data/bt_gk_map.csv` to ensure the AI looks in the right "pools" for keywords.
4.  **Threshold Tuning:** If the AI is too "brave" (giving wrong AUTO tags), we can raise the `AUTO_THRESHOLD` in `config.py`.

---

## 6. Technical Architecture

*   **Backend:** FastAPI (Python 3.10+)
*   **Model:** `BAAI/bge-m3` (Running locally on CPU or GPU)
*   **Integration:** Google Apps Script connects the Sheet to the Local Server.
*   **Performance:** Uses `joblib` caching for embeddings, so processing 1,000 SKUs takes seconds after the first run.

---

## Summary for Management
This system replaces manual labor with **intelligent automation**. It doesn't just "find words"; it **understands food**. By leveraging local AI models, we maintain data privacy, eliminate API costs, and achieve human-level tagging speed.
