"""Main population of the 83-window grid (EAJ revision R6, 8 Dec 2026).

R6 makes the reported claims including those never paid (restored, type known at notification, untyped claims calibrated
with Material: results/rev/grid_np4) the main analysis; R5 used the reported claims with a payment (results/rev/grid).
R6, 9 Dec 2026: the data provider confirmed that the claim type, including "no liability" (Unspecified), is
recorded by the claims handler at notification, so the main population is results/rev/grid_np2 (Unspecified keeps its own
type indicator and calibration group); grid_np4 (Unspecified pooled with Material) is a comparison.
R6, 9 Dec evening: the reserve history shows that in the extract 'no liability' marks claims closed without payment
(no such claim open at the end of the data), so it is an outcome; the main population is results/rev/grid_np3 (type
unknown until the first payment), grid_np2 is reported as an upper bound and grid_np4 as a comparison.
GRID_MAIN=grid reproduces the R5 tables.  The paid-only and the type-unknown-until-first-payment (grid_np3) populations are
comparisons."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.environ.get("GRID_MAIN", "grid_np3")
GRID_DIR = os.path.join(ROOT, "results/rev", MAIN)
EVAL = os.path.join(GRID_DIR, "eval_final")
PAID_DIR = os.path.join(ROOT, "results/rev", "grid")
