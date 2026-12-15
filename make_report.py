"""Generate report.pdf summarizing the validation/split approach and the December chart."""
from fpdf import FPDF

pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
pdf.cell(0, 10, "Freight Rate Prediction - Report", ln=True)

pdf.set_font("Helvetica", "B", 12)
pdf.ln(4)
pdf.cell(0, 8, "Train/test validation and split approach", ln=True)
pdf.set_font("Helvetica", "", 11)
body = (
    "train-test.csv covers Jan 1 - Oct 31, 2025. The validation.csv and "
    "december-chart-inputs.csv targets are entirely in the future (Nov-Dec 2025) "
    "relative to the labeled data, so a random split would let the model see "
    "rows from the same time period it needs to predict and overstate accuracy.\n\n"
    "Instead, a time-based holdout was used: trained on Jan-Aug 2025, validated "
    "on the most recent two months (Sep-Oct 2025), which mimics forecasting "
    "forward into unseen time. Holdout result: MAE $146.53, MAPE 7.00%.\n\n"
    "After validating the approach, the final model was refit on all of "
    "train-test.csv before producing predictions for validation.csv and "
    "december-chart-inputs.csv.\n\n"
    "Data-quality issues found and fixed:\n"
    "- 292 rows had negative 'weight' values (impossible for a shipment weight) "
    "- treated as a sign-entry error and corrected by taking the absolute value.\n"
    "- 'weight' and 'market_index' had a small number of missing values - "
    "imputed with the training median.\n\n"
    "Model: HistGradientBoostingRegressor (scikit-learn), chosen because it "
    "natively handles categorical features (pickup/delivery/equipment) and "
    "captures non-linear interactions between distance, lane, and timing "
    "without manual encoding. Distance was by far the strongest single "
    "predictor of rate (correlation 0.91); market_index and quote_signal "
    "were weak individually (|corr| < 0.04) but still included for the model "
    "to combine with other features.\n\n"
    "December chart note: december-chart-inputs.csv does not include "
    "market_index/quote_signal, but those two fields matter a lot for this "
    "specific lane - the 32 historical Lexington-to-Fort Wayne loads track "
    "market_index closely (rate rises and falls with it through the year). "
    "An earlier version of this pipeline filled them with a flat full-year "
    "median, which produced a nearly flat chart and threw away real signal. "
    "validation.csv already contains real, observed market_index/"
    "quote_signal values for every day of December 2025 (150-220 other "
    "loads per day), so the final pipeline uses the actual daily average "
    "from that data instead of a guessed constant. Honest result: the chart "
    "is still nearly flat (about $899-$901 for the whole month, small bumps "
    "on Dec 18 and Dec 25). The model's rate for a 360-mile lane is driven "
    "almost entirely by distance and lane; market_index and quote_signal "
    "have only a weak effect on predictions, and no strong seasonal or "
    "day-of-week pattern is learned for this lane."
)
pdf.multi_cell(0, 6, body)

pdf.ln(4)
pdf.set_font("Helvetica", "B", 12)
pdf.cell(0, 8, "December prediction chart (from score.py)", ln=True)
pdf.image("scorer_results/candidate_december.png", w=180)

pdf.output("report.pdf")
print("wrote report.pdf")
