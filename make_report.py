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
    "December chart note: because december-chart-inputs.csv fixes the lane, "
    "equipment and weight and does not vary market_index/quote_signal, those "
    "were held at their training medians; only day-of-week/day-of-year change "
    "across the 31 rows. Those two features had negligible correlation with "
    "rate in training, which is why the resulting chart is nearly flat - the "
    "model found no strong short-term seasonal effect isolated to this single "
    "fixed lane."
)
pdf.multi_cell(0, 6, body)

pdf.ln(4)
pdf.set_font("Helvetica", "B", 12)
pdf.cell(0, 8, "December prediction chart (from score.py)", ln=True)
pdf.image("scorer_results/candidate_december.png", w=180)

pdf.output("report.pdf")
print("wrote report.pdf")
