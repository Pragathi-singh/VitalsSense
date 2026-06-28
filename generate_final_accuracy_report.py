"""Generate final accuracy PDF report from the latest fast run artifacts."""
from pathlib import Path
import json

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet


def build_report() -> None:
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    metrics = json.loads(Path("metrics_summary.json").read_text(encoding="utf-8"))
    cv = json.loads(Path("models/cross_validation.json").read_text(encoding="utf-8"))
    story = [
        Paragraph("Final rPPG Accuracy Training Report", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph("Summary", styles["Heading2"]),
        Paragraph(
            f"Final run backend: {metrics.get('device', 'unknown')}. "
            f"MAE: {metrics['mae']:.2f} BPM, RMSE: {metrics['rmse']:.2f} BPM, "
            f"R2: {metrics['r2']:.3f}, Pearson: {metrics['pearson']:.3f}.",
            styles["BodyText"],
        ),
        Spacer(1, 0.15 * inch),
        Paragraph("Validation Protocol", styles["Heading2"]),
        Paragraph("Subject-wise split with no subject leakage. Samples are quality-filtered and sample-weighted.", styles["BodyText"]),
        Spacer(1, 0.15 * inch),
        Paragraph("Fold Metrics", styles["Heading2"]),
    ]
    for fold in cv["folds"]:
        story.append(
            Paragraph(
                f"Fold {fold['fold']}: MAE {fold['mae']:.2f}, RMSE {fold['rmse']:.2f}, "
                f"R2 {fold['r2']:.3f}, Pearson {fold['pearson']:.3f}.",
                styles["BodyText"],
            )
        )
    images = [
        Path("graphs/evaluation/actual_vs_predicted_bpm.png"),
        Path("graphs/evaluation/bland_altman_plot.png"),
        Path("graphs/evaluation/error_histogram.png"),
        Path("graphs/evaluation/prediction_drift_analysis.png"),
        Path("graphs/evaluation/confidence_analysis.png"),
        Path("graphs/training/final_accuracy_training_curve.png"),
        Path("graphs/signal_processing/signal_quality_distribution.png"),
    ]
    for image in images:
        if image.exists():
            story.append(PageBreak())
            story.append(Paragraph(image.stem.replace("_", " ").title(), styles["Heading2"]))
            story.append(Image(str(image), width=6.5 * inch, height=4.0 * inch))
    for target in [reports / "final_accuracy_report.pdf", reports / "evaluation_report.pdf", reports / "training_report.pdf"]:
        SimpleDocTemplate(str(target), pagesize=A4).build(list(story))


if __name__ == "__main__":
    build_report()
