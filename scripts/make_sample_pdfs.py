"""Generate small synthetic sample papers (original text, fictional results; free to redistribute)."""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

NOTE = "Synthetic sample document created for ResearchGPT testing. All results are fictional."

PAPERS = {
    "sample_gnn_molecules.pdf": (
        "Message-Passing Networks for Molecular Property Prediction on QM-Lite",
        [
            ("Abstract",
             "We study whether a compact message-passing graph neural network can predict the atomization energy of small "
             "organic molecules. Our model, MolMP, reaches a mean absolute error of 0.42 eV on the QM-Lite benchmark, "
             "compared with 0.61 eV for a fingerprint-based random forest baseline. We conclude that learned graph "
             "representations outperform hand-crafted fingerprints on small molecules."),
            ("Methodology",
             "The QM-Lite dataset contains 12,000 molecules with at most 20 heavy atoms. Each molecule is represented as a "
             "graph whose nodes are atoms and whose edges are chemical bonds. MolMP stacks four message-passing layers with "
             "a hidden size of 128 and a sum read-out. Training used the Adam optimizer with a learning rate of 0.001 for "
             "200 epochs. The data were split 80/10/10 into training, validation and test sets using scaffold splitting. "
             "Performance is evaluated with mean absolute error in electron volts."),
            ("Results and Limitations",
             "MolMP improves over the baseline by roughly 31 percent in mean absolute error. An ablation removing bond-type "
             "features raised the error to 0.55 eV. The study has several limitations. It only covers small organic "
             "molecules with up to 20 heavy atoms, it does not use three-dimensional conformer information, and all "
             "experiments were run with a single random seed. Future work will investigate larger molecules and "
             "uncertainty estimation."),
        ],
    ),
    "sample_crop_yield.pdf": (
        "Satellite Time Series and Machine Learning for Regional Wheat Yield Forecasting",
        [
            ("Abstract",
             "Early estimates of wheat yield help farmers and policy makers plan storage and trade. We forecast district "
             "level wheat yield from Sentinel-2 vegetation indices using a random forest and an LSTM network. The LSTM "
             "achieves a coefficient of determination of 0.81 on held-out districts, while the random forest reaches 0.74."),
            ("Methodology",
             "We collected Sentinel-2 imagery for 140 districts over three growing seasons and computed the normalized "
             "difference vegetation index every ten days. Official district yield statistics served as labels. The LSTM "
             "receives the full time series of vegetation indices, whereas the random forest uses seasonal summary "
             "statistics. Districts were split spatially to avoid leakage between training and test regions. Model "
             "quality is reported as R squared and root mean squared error in tonnes per hectare."),
            ("Discussion and Limitations",
             "Forecasts made two months before harvest were only slightly less accurate than end-of-season forecasts. The "
             "main limitation is geographic scope: all districts belong to a single agro-climatic region and only three "
             "seasons were available, so generalization to other climates is untested. Cloud cover also created gaps in "
             "the time series that were filled by linear interpolation. Future work should add weather variables and "
             "test transfer to other regions."),
        ],
    ),
}


def build_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    flow = []
    for i, (head, body) in enumerate(sections):
        if i == 0:
            flow += [Paragraph(title, st["Title"]), Paragraph(NOTE, st["Italic"]), Spacer(1, 12)]
        flow += [Paragraph(head, st["Heading2"]), Paragraph(body, st["BodyText"])]
        if i < len(sections) - 1:
            flow.append(PageBreak())
    doc.build(flow)


def main(out_dir: str = "data/samples") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (title, sections) in PAPERS.items():
        build_pdf(out / name, title, sections)
        print("wrote", out / name)


if __name__ == "__main__":
    main(*sys.argv[1:])
