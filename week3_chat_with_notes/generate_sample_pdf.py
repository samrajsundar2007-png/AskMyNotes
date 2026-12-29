"""
generate_sample_pdf.py — Creates data/sample_notes.pdf (10 pages, text-based).

Each page covers a distinct "Introduction to Machine Learning" topic so page
citations in retrieval evaluation and RAG answers are genuinely meaningful.
All text is original study material written for this internship project.

Usage:
    python generate_sample_pdf.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUTPUT_PDF = Path(__file__).parent / "data" / "sample_notes.pdf"


def _make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=colors.HexColor("#2B5B84"),
            spaceAfter=4,
            letterSpacing=1,
        ),
        "title": ParagraphStyle(
            "PageTitle",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17.5,
            leading=21,
            textColor=colors.HexColor("#14283D"),
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=14.5,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.4,
            textColor=colors.HexColor("#222222"),
            spaceAfter=4.5,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.4,
            leading=13.0,
            leftIndent=15,
            firstLineIndent=-9,
            textColor=colors.HexColor("#222222"),
            spaceAfter=2.8,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9.2,
            leading=12.8,
            textColor=colors.HexColor("#1B365D"),
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.9,
            leading=11.2,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.3,
            textColor=colors.HexColor("#222222"),
        ),
    }


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(colors.HexColor("#D0D7DE"))
    canvas.setLineWidth(0.6)
    canvas.line(0.75 * inch, 0.62 * inch, width - 0.75 * inch, 0.62 * inch)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#5C6B7A"))
    canvas.drawString(
        0.75 * inch,
        0.42 * inch,
        "Introduction to Machine Learning — Skill Nexis Study Notes",
    )
    canvas.drawRightString(width - 0.75 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(rows: list[list[str]], col_widths: list[float], styles: dict[str, ParagraphStyle]) -> Table:
    formatted = []
    for r_idx, row in enumerate(rows):
        style_key = "table_header" if r_idx == 0 else "table_cell"
        formatted.append([Paragraph(cell, styles[style_key]) for cell in row])
    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F7FAFC"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
            ]
        )
    )
    return tbl


def _callout(text: str, styles: dict[str, ParagraphStyle]) -> Table:
    box = Table([[Paragraph(text, styles["callout"])]], colWidths=[7.0 * inch])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF4FA")),
                ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#2B5B84")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return box


def _page_banner(kicker: str, title: str, styles: dict[str, ParagraphStyle]) -> list:
    return [
        Paragraph(kicker.upper(), styles["kicker"]),
        Paragraph(title, styles["title"]),
        HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2B5B84"), spaceAfter=10),
    ]


def build_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _make_styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.68 * inch,
        title="Introduction to Machine Learning — Study Notes",
        author="Skill Nexis GenAI Internship",
    )

    story: list = []

    # ------------------------------------------------------------------ PAGE 1
    story += _page_banner(
        "Chapter 1  |  Overview",
        "Foundations of Machine Learning",
        styles,
    )
    story.append(
        Paragraph(
            "Machine learning (ML) is a subfield of artificial intelligence in which computer "
            "systems learn patterns directly from data instead of relying on explicitly coded "
            "if-else rules. In traditional programming, engineers supply rules and input data "
            "to produce answers. In machine learning, engineers supply historical data and "
            "desired outcomes, and the learning algorithm infers the rules as a mathematical "
            "model that can generalize to unseen inputs.",
            styles["body"],
        )
    )
    story.append(Paragraph("Core Components of a Learning System", styles["h2"]))
    for item in [
        "<b>Data:</b> Examples collected from the real world, usually organized into input features (X) and, when available, target labels (y).",
        "<b>Model family:</b> A parameterized function (such as a linear equation, decision tree, or neural network) that maps inputs to predictions.",
        "<b>Objective (loss) function:</b> A mathematical score measuring how far predictions are from the desired behavior.",
        "<b>Optimizer:</b> A procedure that adjusts the model's internal parameters to reduce the loss on training data.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("The End-to-End Machine Learning Workflow", styles["h2"]))
    story.append(
        Paragraph(
            "Practical ML projects rarely jump straight to model training. A reliable workflow "
            "proceeds through seven iterative stages: (1) problem framing and success metrics, "
            "(2) data collection and auditing, (3) data cleaning and feature engineering, "
            "(4) splitting into training, validation, and test sets, (5) model training and "
            "hyperparameter tuning, (6) unbiased evaluation on held-out test data, and "
            "(7) deployment with ongoing monitoring. Skipping problem framing or data quality "
            "checks is the most common reason student and industry projects underperform.",
            styles["body"],
        )
    )
    story.append(Paragraph("Key Terminology", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Term", "Definition", "Concrete Example"],
                ["Feature", "An individual measurable input attribute used by the model.", "Square footage or number of bedrooms for a house."],
                ["Label / Target", "The ground-truth output value the model aims to predict.", "Sale price in dollars, or spam vs. not spam."],
                ["Parameters", "Values learned automatically during training.", "Weights and bias terms inside a linear model."],
                ["Hyperparameters", "Configuration settings chosen before training begins.", "Tree depth, learning rate, or k in k-NN."],
                ["Generalization", "Ability to perform accurately on brand-new, unseen data.", "A spam filter catching emails written after launch."],
            ],
            [1.4 * inch, 2.9 * inch, 2.7 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        _callout(
            "Key takeaway: A model is useful only when it generalizes to unseen data. "
            "Memorizing the training examples gives high apparent scores during practice "
            "but fails once real users submit new inputs.",
            styles,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 2
    story += _page_banner(
        "Chapter 2  |  Learning Paradigm",
        "Supervised Learning: Classification and Regression",
        styles,
    )
    story.append(
        Paragraph(
            "Supervised learning trains a model on labeled examples where every input vector "
            "x is paired with a known ground-truth target y. The algorithm compares its "
            "predictions against the true labels and iteratively adjusts parameters to minimize "
            "prediction error. Supervised tasks fall into two main categories depending on the "
            "type of target variable.",
            styles["body"],
        )
    )
    story.append(Paragraph("Classification vs. Regression", styles["h2"]))
    for item in [
        "<b>Binary classification:</b> Predicts one of two discrete classes, such as email spam detection (spam / not spam) or tumor screening (malignant / benign).",
        "<b>Multiclass classification:</b> Assigns each input to one of three or more mutually exclusive categories, such as classifying handwritten digits 0 through 9.",
        "<b>Regression:</b> Predicts a continuous numerical quantity, such as forecasting monthly apartment rent, battery remaining life, or daily energy demand.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Common Supervised Algorithms", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Algorithm", "Typical Task", "Main Strength", "Key Limitation"],
                ["Linear Regression", "Regression", "Fast, interpretable coefficients; strong baseline.", "Assumes a linear relationship between features and target."],
                ["Logistic Regression", "Classification", "Outputs calibrated class probabilities; simple to regularize.", "Struggles with complex nonlinear decision boundaries."],
                ["Decision Tree", "Both", "Handles nonlinearities and mixed feature types; visual rules.", "Deep trees easily overfit small datasets."],
                ["Random Forest", "Both", "Averages many trees to reduce variance; strong out-of-the-box accuracy.", "Larger memory footprint and less interpretable than one tree."],
                ["k-Nearest Neighbors (k-NN)", "Both", "No explicit training phase; intuitive distance-based reasoning.", "Slow prediction on large datasets; sensitive to feature scale."],
                ["Support Vector Machine (SVM)", "Both", "Effective in high-dimensional spaces using margin maximization.", "Sensitive to kernel/hyperparameter choice; scales poorly to millions of rows."],
            ],
            [1.65 * inch, 1.0 * inch, 2.25 * inch, 2.1 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("How k-Nearest Neighbors Makes Predictions", styles["h2"]))
    story.append(
        Paragraph(
            "k-Nearest Neighbors stores the training examples in memory. When a new query point "
            "arrives, k-NN computes its distance (commonly Euclidean distance) to every stored "
            "training point, selects the k closest neighbors, and predicts the majority class "
            "for classification or the average target value for regression. A very small value "
            "such as k = 1 reacts strongly to noisy outliers, while a very large k oversmooths "
            "local patterns.",
            styles["body"],
        )
    )
    story.append(
        _callout(
            "Practical tip: Always start with a simple baseline such as Linear Regression "
            "or Logistic Regression before moving to complex models. If a sophisticated model "
            "barely beats the baseline, the bottleneck is usually data quality or missing features.",
            styles,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 3
    story += _page_banner(
        "Chapter 3  |  Learning Paradigm",
        "Unsupervised Learning: Clustering and Structure",
        styles,
    )
    story.append(
        Paragraph(
            "Unsupervised learning discovers hidden structure inside unlabeled data where no "
            "target variable y is provided. Instead of predicting a known answer, the model "
            "groups similar points together, compresses correlated features, or flags unusual "
            "observations that deviate from the norm. This makes unsupervised methods valuable "
            "for exploratory analysis, customer segmentation, and preprocessing pipelines.",
            styles["body"],
        )
    )
    story.append(Paragraph("Clustering with k-Means", styles["h2"]))
    story.append(
        Paragraph(
            "The k-Means algorithm partitions a dataset into k non-overlapping clusters by "
            "minimizing inertia — the sum of squared distances from each point to its assigned "
            "cluster center (centroid). It repeats three simple steps until assignments stop "
            "changing:",
            styles["body"],
        )
    )
    for item in [
        "<b>Step 1 — Initialize:</b> Choose k initial centroids (commonly via k-Means++ so centers start spread apart).",
        "<b>Step 2 — Assign:</b> Assign every data point to the cluster whose centroid is closest.",
        "<b>Step 3 — Update:</b> Recompute each centroid as the mean of all points currently assigned to that cluster.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))
    story.append(
        Paragraph(
            "To pick a reasonable number of clusters k, practitioners often inspect the elbow "
            "plot of inertia versus k and look for the bend where adding more clusters yields "
            "diminishing reductions in inertia. Unlike k-Means, density-based methods such as "
            "DBSCAN do not require choosing k in advance and can discover arbitrarily shaped "
            "clusters while marking sparse points as noise.",
            styles["body"],
        )
    )

    story.append(Paragraph("Dimensionality Reduction and Anomaly Detection", styles["h2"]))
    story.append(
        Paragraph(
            "Principal Component Analysis (PCA) projects high-dimensional numeric data onto "
            "orthogonal directions called principal components that capture the maximum "
            "possible variance. Keeping only the top components compresses storage, speeds up "
            "downstream models, and removes multicollinearity. For two-dimensional visualization, "
            "nonlinear methods such as t-SNE and UMAP preserve local neighborhoods so similar "
            "records appear close together. Anomaly detection learns what typical data looks "
            "like so rare events — such as faulty sensor readings or unusual network traffic — "
            "stand out for human review.",
            styles["body"],
        )
    )

    story.append(Paragraph("Supervised vs. Unsupervised Learning", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Aspect", "Supervised Learning", "Unsupervised Learning"],
                ["Training data", "Input-output pairs (x, y) with ground-truth labels.", "Inputs (x) only; no target labels provided."],
                ["Main goal", "Predict accurate labels or values for new inputs.", "Discover clusters, patterns, or compact representations."],
                ["Evaluation", "Direct comparison against true labels (accuracy, RMSE).", "Indirect metrics (inertia, silhouette score, human inspection)."],
                ["Example uses", "Credit default prediction, image classification.", "Customer segmentation, topic discovery, PCA compression."],
            ],
            [1.4 * inch, 2.8 * inch, 2.8 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Note: Two related paradigms sit alongside these pillars. Semi-supervised learning "
            "combines a small labeled set with a large unlabeled pool, while reinforcement "
            "learning trains an agent to maximize cumulative reward through trial-and-error "
            "interaction with an environment.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 4
    story += _page_banner(
        "Chapter 4  |  Data Preparation",
        "Data Preprocessing and Feature Engineering",
        styles,
    )
    story.append(
        Paragraph(
            "Raw datasets collected from forms, sensors, or web logs almost always contain "
            "missing entries, inconsistent text categories, outliers, and features measured on "
            "wildly different numeric scales. Careful preprocessing turns messy records into "
            "clean numerical matrices that algorithms can learn from reliably.",
            styles["body"],
        )
    )
    story.append(Paragraph("Handling Missing Values and Categorical Features", styles["h2"]))
    for item in [
        "<b>Missing numeric values:</b> Replace gaps with the training mean or median (median is safer when outliers exist), or add a binary 'was missing' indicator flag when absence itself is informative.",
        "<b>Missing categorical values:</b> Impute with the most frequent category or treat missingness as an explicit 'Unknown' category.",
        "<b>One-hot encoding:</b> Converts nominal categories with no natural order (such as city names: Mumbai, Delhi, Chennai) into separate binary columns so the model does not invent a fake numeric ranking.",
        "<b>Ordinal encoding:</b> Maps ordered categories (such as Low = 0, Medium = 1, High = 2) to integers that preserve their true sequence.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Feature Scaling: Normalization vs. Standardization", styles["h2"]))
    story.append(
        Paragraph(
            "Distance-based algorithms (k-NN, k-Means, SVMs) and gradient-based models "
            "(Logistic Regression, Neural Networks) are sensitive to feature magnitude. If "
            "annual income ranges from 20,000 to 200,000 while age ranges from 18 to 70, "
            "income dominates distance calculations unless features are scaled. Two common "
            "scalers are:",
            styles["body"],
        )
    )
    story.append(
        _styled_table(
            [
                ["Method", "Formula", "Output Range", "When to Prefer"],
                ["Min-Max Normalization", "x' = (x - x_min) / (x_max - x_min)", "Fixed interval [0, 1]", "When values have natural bounds (e.g., pixel intensities 0–255)."],
                ["Z-Score Standardization", "z = (x - mean) / std", "Mean 0, std 1 (unbounded)", "Default choice for linear models, PCA, and data with mild outliers."],
            ],
            [1.65 * inch, 2.05 * inch, 1.35 * inch, 1.95 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("Preventing Data Leakage and Splitting Properly", styles["h2"]))
    story.append(
        Paragraph(
            "Data leakage happens when information from the validation or test set accidentally "
            "influences training. A classic mistake is computing the mean and standard deviation "
            "across the entire dataset before splitting into train and test sets. Instead, always "
            "split first, fit imputers, encoders, and scalers strictly on the training set, and "
            "apply those exact fitted statistics to transform validation and test data.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Standard data splitting uses three disjoint partitions: a training set (for example "
            "70%) to fit model parameters, a validation set (15%) to tune hyperparameters, and "
            "an untouched test set (15%) reserved for the final evaluation. For imbalanced "
            "classification, stratified splitting preserves class ratios across every split. "
            "When datasets are small, k-fold cross-validation rotates the validation role across "
            "k equal folds and averages the resulting scores for a much steadier estimate.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 5
    story += _page_banner(
        "Chapter 5  |  Generalization",
        "Overfitting, Underfitting, and the Bias-Variance Tradeoff",
        styles,
    )
    story.append(
        Paragraph(
            "Choosing the right model complexity is a balancing act. A model that is too simple "
            "misses genuine patterns in the data, while a model that is overly flexible memorizes "
            "random noise alongside the true signal. Both failures hurt real-world performance, "
            "but they show distinct signatures when you compare training error and validation error.",
            styles["body"],
        )
    )
    story.append(Paragraph("Underfitting vs. Overfitting", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Condition", "Training Error", "Validation Error", "Typical Cause", "Best Remedies"],
                ["Underfitting (High Bias)", "High", "High", "Model too simple, missing features, excessive regularization.", "Use a richer model, engineer better features, train longer."],
                ["Good Fit (Balanced)", "Low", "Low (close to train)", "Capacity matches the underlying signal.", "Keep as candidate; verify on untouched test set."],
                ["Overfitting (High Variance)", "Very low", "High (large gap)", "Model too complex, tiny dataset, noisy features, too many epochs.", "Collect more data, regularize, prune/simplify, apply early stopping."],
            ],
            [1.4 * inch, 0.9 * inch, 1.05 * inch, 1.85 * inch, 1.8 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("The Bias-Variance Tradeoff", styles["h2"]))
    story.append(
        Paragraph(
            "Expected prediction error decomposes conceptually into three pieces: squared bias "
            "(systematic error from overly rigid modeling assumptions), variance (sensitivity "
            "to fluctuations in whichever training sample was collected), and irreducible noise "
            "inherent in the data itself. Increasing model complexity usually reduces bias while "
            "increasing variance. The sweet spot sits at the minimum of total validation error, "
            "not at zero training error.",
            styles["body"],
        )
    )

    story.append(Paragraph("Regularization Techniques to Combat Overfitting", styles["h2"]))
    for item in [
        "<b>L1 Regularization (Lasso):</b> Adds a penalty proportional to the sum of absolute weights (lambda * sum(|w|)). It drives less useful feature weights all the way to zero, performing automatic feature selection and producing sparse models.",
        "<b>L2 Regularization (Ridge):</b> Adds a penalty proportional to the sum of squared weights (lambda * sum(w^2)). It shrinks large weights smoothly toward zero without eliminating them completely, stabilizing models when features are correlated.",
        "<b>Elastic Net:</b> Combines both L1 and L2 penalties to balance sparsity with stability.",
        "<b>Dropout (for neural networks):</b> Randomly disables a fraction of neurons during each training step so the network cannot co-adapt or rely on single brittle pathways.",
        "<b>Early stopping:</b> Monitors validation loss at the end of every epoch and halts training as soon as validation loss begins climbing persistently, restoring the best checkpoint.",
        "<b>Data augmentation:</b> Synthetically enlarges the training set with label-preserving transforms such as small image rotations or crops.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))
    story.append(
        _callout(
            "Diagnostic habit: Always plot or log training score alongside validation score. "
            "A widening gap between nearly perfect training performance and stagnant validation "
            "performance is the hallmark symptom of overfitting.",
            styles,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 6
    story += _page_banner(
        "Chapter 6  |  Model Assessment",
        "Evaluation Metrics for Classification and Regression",
        styles,
    )
    story.append(
        Paragraph(
            "A single metric rarely tells the entire story. Picking an evaluation metric that "
            "matches the real cost of mistakes is essential — especially when classes are "
            "imbalanced or large numerical errors carry disproportionate penalties.",
            styles["body"],
        )
    )
    story.append(Paragraph("The Confusion Matrix and Classification Metrics", styles["h2"]))
    story.append(
        Paragraph(
            "For binary classification, predictions fall into four counts: True Positives (TP: "
            "correctly flagged positive), True Negatives (TN: correctly flagged negative), False "
            "Positives (FP: false alarms), and False Negatives (FN: missed positives).",
            styles["body"],
        )
    )
    for item in [
        "<b>Accuracy = (TP + TN) / (TP + TN + FP + FN):</b> Overall share of correct predictions. Works well only when classes are balanced.",
        "<b>Precision = TP / (TP + FP):</b> Out of everything predicted positive, how many actually are positive. Prioritize precision when false alarms are costly (e.g., blocking a legitimate email or suspending a valid account).",
        "<b>Recall (Sensitivity) = TP / (TP + FN):</b> Out of all true positives, how many the model caught. Prioritize recall when missing a positive is dangerous (e.g., cancer screening or fraud detection).",
        "<b>F1-Score = 2 * (Precision * Recall) / (Precision + Recall):</b> The harmonic mean of precision and recall, rewarding models that balance both rather than gaming one.",
        "<b>ROC-AUC:</b> Plots True Positive Rate against False Positive Rate across all probability thresholds. AUC measures ranking quality (1.0 is perfect, 0.5 is random guessing). On severely imbalanced datasets, a Precision-Recall (PR) curve is often more informative.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(
        _callout(
            "Why accuracy misleads on imbalanced data: Suppose a fraud dataset has 950 normal "
            "transactions and 50 fraudulent ones (5% fraud). A lazy dummy classifier that "
            "predicts 'normal' for every transaction achieves 95.0% accuracy — yet its fraud "
            "recall is 0% and it misses every single fraudulent charge.",
            styles,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("Regression Metrics", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Metric", "Formula Summary", "Units", "Behavior & Interpretation"],
                ["MAE", "Mean of |y - y_hat|", "Same as target", "Easy to interpret; robust to occasional large outliers."],
                ["MSE", "Mean of (y - y_hat)^2", "Squared target units", "Squares errors, so large misses receive heavy penalties."],
                ["RMSE", "Square root of MSE", "Same as target", "Penalizes big errors like MSE while remaining in readable target units."],
                ["R-squared (R2)", "1 - (SS_res / SS_tot)", "Unitless", "Fraction of target variance explained; 1.0 is exact fit, 0.0 matches predicting the mean."],
            ],
            [1.2 * inch, 1.75 * inch, 1.25 * inch, 2.8 * inch],
            styles,
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 7
    story += _page_banner(
        "Chapter 7  |  Optimization",
        "Gradient Descent and Loss Functions",
        styles,
    )
    story.append(
        Paragraph(
            "Training most parametric machine learning models means finding parameter values "
            "that minimize a loss (cost) function measuring prediction error across the training "
            "set. Common loss functions include Mean Squared Error (MSE) for regression and "
            "binary cross-entropy (log loss) for classification. When no simple closed-form "
            "solution exists, we solve the optimization problem iteratively using gradient descent.",
            styles["body"],
        )
    )
    story.append(Paragraph("Intuition and Update Rule", styles["h2"]))
    story.append(
        Paragraph(
            "Imagine standing on a foggy mountainside and wanting to reach the lowest valley. "
            "You feel the slope beneath your feet and take a step downhill. Mathematically, the "
            "gradient vector points in the direction of steepest ascent, so moving in the "
            "opposite (negative) direction decreases the loss fastest locally. At each iteration "
            "the parameter vector theta is updated according to:",
            styles["body"],
        )
    )
    story.append(
        _callout(
            "Gradient descent update rule:   theta_new = theta_old - alpha * gradient(Loss(theta_old))   "
            "— where alpha is the learning rate controlling step size.",
            styles,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("Effect of the Learning Rate (alpha)", styles["h2"]))
    for item in [
        "<b>Learning rate too small:</b> Updates crawl downhill extremely slowly, wasting compute time and risking getting stalled on flat plateaus.",
        "<b>Learning rate too large:</b> Steps overshoot the minimum valley floor, causing the loss to bounce wildly back and forth or even diverge to infinity.",
        "<b>Learning rate well tuned:</b> Loss decreases steadily and settles smoothly near a minimum. Schedules such as cosine decay lower alpha gradually as training progresses.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Three Variants of Gradient Descent", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Variant", "Samples per Step", "Pros", "Cons"],
                ["Batch Gradient Descent", "Entire training set (N)", "Exact, smooth gradient direction; deterministic curve.", "Very slow and memory-heavy on large datasets."],
                ["Stochastic GD (SGD)", "Single example (1)", "Fast updates; noise can help escape shallow local minima.", "High-variance, jittery loss path; harder to vectorize."],
                ["Mini-Batch GD", "Small batch (e.g., 32–256)", "Best balance: fast GPU/CPU vectorization and stable convergence.", "Adds batch size as an extra hyperparameter to tune."],
            ],
            [1.65 * inch, 1.45 * inch, 2.05 * inch, 1.85 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Adaptive Optimizers: Momentum and Adam", styles["h2"]))
    story.append(
        Paragraph(
            "Momentum accelerates vanilla gradient descent by keeping a running velocity average "
            "of past gradients, smoothing out oscillations in narrow ravines. The Adam optimizer "
            "(Adaptive Moment Estimation) combines momentum with per-parameter adaptive learning "
            "rates scaled by recent squared gradients. Because Adam converges reliably with "
            "minimal manual tuning, it is the default starting optimizer for most neural networks.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 8
    story += _page_banner(
        "Chapter 8  |  Deep Learning Basics",
        "Neural Networks, Activations, and Backpropagation",
        styles,
    )
    story.append(
        Paragraph(
            "Artificial neural networks are flexible function approximators inspired loosely by "
            "how biological neurons pass signals. The fundamental building block is a single "
            "artificial neuron (or perceptron), which computes a weighted sum of its inputs, "
            "adds a bias term, and passes the result through a nonlinear activation function: "
            "y = f(w_1*x_1 + w_2*x_2 + ... + w_n*x_n + b).",
            styles["body"],
        )
    )
    story.append(Paragraph("Multi-Layer Perceptron (MLP) Architecture", styles["h2"]))
    for item in [
        "<b>Input layer:</b> Receives the raw numerical feature vector (no learnable weights).",
        "<b>Hidden layer(s):</b> Intermediate layers of neurons that learn increasingly abstract feature representations. Stacking multiple hidden layers makes a network 'deep'.",
        "<b>Output layer:</b> Produces the final prediction — for example, a single linear value for regression, one sigmoid probability for binary classification, or softmax probabilities for multiclass classification.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Why Activation Functions Matter", styles["h2"]))
    story.append(
        Paragraph(
            "Without nonlinear activation functions, stacking ten linear layers collapses "
            "mathematically into a single linear transformation and cannot model curved "
            "boundaries. Common activations include:",
            styles["body"],
        )
    )
    story.append(
        _styled_table(
            [
                ["Activation", "Formula", "Output Range", "Common Usage & Note"],
                ["Sigmoid", "1 / (1 + e^-z)", "(0, 1)", "Binary output probabilities; saturates at extremes causing vanishing gradients in deep layers."],
                ["Tanh", "(e^z - e^-z) / (e^z + e^-z)", "(-1, 1)", "Zero-centered unlike sigmoid, though still prone to saturation."],
                ["ReLU", "max(0, z)", "[0, infinity)", "Default hidden-layer activation; fast and avoids positive-side saturation. Can suffer 'dying ReLU'."],
                ["Softmax", "e^z_i / sum(e^z_j)", "(0, 1), sums to 1", "Multiclass output layer to turn raw logits into class probabilities."],
            ],
            [1.05 * inch, 1.85 * inch, 1.15 * inch, 2.95 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("Forward Propagation and Backpropagation", styles["h2"]))
    story.append(
        Paragraph(
            "Training a neural network alternates between two passes. During forward propagation, "
            "input features flow layer by layer through weights, biases, and activations to "
            "produce a prediction, and a loss function scores the error. During backpropagation, "
            "the network applies the chain rule of calculus in reverse — from the output layer "
            "back to the first hidden layer — to compute exact gradients of the loss with "
            "respect to every weight and bias. An optimizer such as SGD or Adam then uses those "
            "gradients to update the parameters.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 9
    story += _page_banner(
        "Chapter 9  |  Model Improvement",
        "Ensembles, Hyperparameter Tuning, and Reproducibility",
        styles,
    )
    story.append(
        Paragraph(
            "Once a clean baseline works, practitioners systematically improve performance by "
            "combining diverse models (ensembles), searching systematically for stronger "
            "hyperparameters, and inspecting learning curves to diagnose whether more data or "
            "more model capacity is needed.",
            styles["body"],
        )
    )
    story.append(Paragraph("Ensemble Learning: Bagging vs. Boosting", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Strategy", "How Models Are Built", "Primary Error Reduced", "Canonical Algorithms"],
                ["Bagging (Bootstrap Aggregating)", "Trains many independent models in parallel on random resampled subsets of the data, then averages or votes.", "Variance (overfitting)", "Random Forest, Bagged Trees"],
                ["Boosting", "Trains weak learners sequentially; each new tree focuses on correcting the residual errors made by prior trees.", "Bias (underfitting) and variance", "AdaBoost, Gradient Boosting, XGBoost, LightGBM"],
            ],
            [1.65 * inch, 2.4 * inch, 1.35 * inch, 1.6 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("Hyperparameter Search Strategies", styles["h2"]))
    for item in [
        "<b>Grid Search:</b> Exhaustively evaluates every combination on a predefined grid of hyperparameter values. Guaranteed to check the full grid, but the number of runs explodes exponentially as more hyperparameters are added.",
        "<b>Random Search:</b> Samples random combinations from specified ranges or distributions. Empirically more efficient than grid search when only a few hyperparameters strongly dominate performance, because it explores far more distinct values per budget.",
        "<b>Always pair search with cross-validation:</b> Never tune hyperparameters against the final held-out test set, or the test score becomes optimistically biased.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Learning Curves and Reproducibility", styles["h2"]))
    story.append(
        Paragraph(
            "A learning curve plots training and validation scores as the number of training "
            "examples increases. If both curves plateau together at a poor score (high bias), "
            "collecting extra data will rarely help — improve features or model capacity instead. "
            "If a wide gap persists between high training accuracy and lower validation accuracy "
            "(high variance), gathering more labeled examples typically narrows the gap.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "For reproducible experiments, fix random seeds across Python, NumPy, and your ML "
            "library; record exact dataset versions, package versions, and hyperparameter configs; "
            "and keep the final test set locked away until all modeling decisions are complete.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------------ PAGE 10
    story += _page_banner(
        "Chapter 10  |  Real-World Practice",
        "Deployment, Monitoring, Ethics, and Glossary",
        styles,
    )
    story.append(
        Paragraph(
            "A high cross-validation score in a Jupyter notebook is only the midpoint of a real "
            "machine learning system. Production models must serve predictions reliably within "
            "latency budgets, stay accurate as the world evolves, and operate transparently and "
            "fairly for the people affected by their decisions.",
            styles["body"],
        )
    )
    story.append(Paragraph("Deployment and Drift Monitoring", styles["h2"]))
    for item in [
        "<b>Serving:</b> Trained models are serialized and exposed behind lightweight REST APIs or batch pipelines alongside their exact fitted preprocessing steps (scalers, encoders, tokenizers).",
        "<b>Data drift:</b> Occurs when the statistical distribution of incoming input features shifts over time (for example, younger customers joining an app or inflation changing home prices).",
        "<b>Concept drift:</b> Occurs when the relationship between inputs and the true target changes (for example, fraudsters inventing new tactics or shopping habits shifting permanently).",
        "<b>Monitoring loop:</b> Track prediction latency, error rates, input feature distributions, and delayed ground-truth accuracy so retraining is triggered before silent decay harms users.",
    ]:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Paragraph("Responsible AI: Fairness, Explainability, and Privacy", styles["h2"]))
    story.append(
        Paragraph(
            "Models trained on historical records can amplify existing human biases. Teams "
            "should evaluate metrics across relevant subgroups rather than looking only at "
            "aggregate accuracy. When high-stakes decisions are involved (such as lending or "
            "healthcare), explainability tools like permutation feature importance and SHAP "
            "values help clarify which features drove a prediction. Finally, sensitive personal "
            "data should be minimized, anonymized where possible, and protected against accidental "
            "leakage through logs or model APIs.",
            styles["body"],
        )
    )

    story.append(Paragraph("Quick-Reference Glossary", styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Term", "Short Definition"],
                ["Cross-Validation", "Rotating train/validation folds to estimate generalization more reliably."],
                ["Epoch", "One complete pass of the optimizer over the entire training dataset."],
                ["Hyperparameter", "A configuration chosen before training (learning rate, k, tree depth)."],
                ["Data Leakage", "Unintentional use of validation/test information during training or preprocessing."],
                ["Overfitting", "Memorizing training noise, causing strong train scores but weak validation scores."],
                ["Regularization", "Constraints (L1, L2, dropout, early stopping) that discourage overly complex models."],
                ["Drift", "Degradation in production caused by changing inputs (data drift) or label rules (concept drift)."],
            ],
            [1.6 * inch, 5.4 * inch],
            styles,
        )
    )

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return output_path


if __name__ == "__main__":
    path = build_pdf()
    print(f"Generated sample PDF at: {path}")
