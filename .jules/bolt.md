## 2025-06-02 - [Batch Processing Optimization: Word Set Pre-calculation]
**Learning:** In batch processing scenarios where thousands of items are compared against a large dictionary (2000+ entries), repeated string normalization and tokenization (split/set) in the inner loop create a significant bottleneck.
**Action:** Pre-calculate normalized word sets for both the dictionary and SKU attributes outside the main loop. This reduced local intersection matching time by ~8x.
