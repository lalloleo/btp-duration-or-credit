"""Run every module in order."""
import regimes
import term_premium

for title, step in [("1. TERM PREMIUM", term_premium.main), ("2. REGIMES", regimes.main)]:
    print(f"\n=== {title} ===")
    step()
