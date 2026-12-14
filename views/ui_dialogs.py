# =============================================================================
# FILE: views/ui_dialogs.py
# =============================================================================
"""
Analysis Configuration Dialogs for PaleoAST

This module implements comprehensive configuration dialogs for all statistical
analyses, with detailed parameter controls and mathematical descriptions.

Design Patterns:
    - Factory Pattern: Dialog factory for different analysis types
    - Strategy Pattern: Different parameter strategies per analysis
    - Observer Pattern: Dialogs observe state for data preview

Author: PaleoAST Development Team
version: 1.1.0
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config.design_system import BorderRadius, Typography, get_palette
from config.i18n import _


class BaseAnalysisDialog(QDialog):
    """
    Base class for all analysis configuration dialogs.

    Provides common functionality:
        - Parameter storage
        - Data validation
        - Preview area
        - Help text display
    """

    parametersChanged = pyqtSignal(dict)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._logger = logging.getLogger(f"{__name__}.BaseAnalysisDialog")
        self._logger.info(f"Dialog opened: '{title}'")

        self._is_dark_theme = False

        self.setWindowTitle(title)
        self.setMinimumSize(600, 500)
        self.setModal(True)

        # Parameter storage
        self._parameters: dict[str, Any] = {}

        # Setup UI
        self._setup_ui()

        # Apply styling
        self._apply_stylesheet()

    def setDarkTheme(self, is_dark: bool) -> None:
        """Set dark/light theme."""
        self._is_dark_theme = is_dark
        self._apply_stylesheet()

    def _setup_ui(self) -> None:
        """Setup base UI structure."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Title label
        t = Typography()
        self._title_label = QLabel(self.windowTitle())
        title_font = QFont(t.family_primary, t.h5_size, QFont.Weight.Bold)
        self._title_label.setFont(title_font)
        layout.addWidget(self._title_label)

        # Main content area
        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        content_widget = QWidget()
        self._content_layout = QVBoxLayout(content_widget)
        self._content_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._content_layout.setContentsMargins(0, 8, 0, 8)

        self._scroll_area.setWidget(content_widget)
        layout.addWidget(self._scroll_area, 1)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self._help_button = QPushButton(_("Help"))
        self._help_button.clicked.connect(self._show_help)
        button_layout.addWidget(self._help_button)

        self._cancel_button = QPushButton(_("Cancel"))
        self._cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self._cancel_button)

        self._run_button = QPushButton(_("Run"))
        self._run_button.clicked.connect(self._on_run_validated)
        self._run_button.setDefault(True)
        button_layout.addWidget(self._run_button)

        layout.addLayout(button_layout)

    def _on_run_validated(self) -> None:
        """Validate parameters before running."""
        try:
            if not self._validate_parameters():
                QMessageBox.warning(self, _("Invalid Parameters"), _("Please check your parameters and try again."))
                return
            self._on_run()
        except Exception as e:
            QMessageBox.critical(self, _("Error"), _("An error occurred: {0}").format(str(e)))

    def _apply_stylesheet(self) -> None:
        """Apply themed stylesheet."""
        c = get_palette(self._is_dark_theme)
        t = Typography()
        r = BorderRadius()
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {c.bg_primary};
            }}
            QLabel {{
                color: {c.text_primary};
                font-size: {t.body_size}px;
            }}
            QGroupBox {{
                color: {c.text_primary};
                font-weight: {t.medium};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                margin-top: {r.lg};
                padding-top: {r.lg};
                padding-left: {r.lg};
                padding-right: {r.lg};
                padding-bottom: {r.lg};
                background-color: {c.bg_secondary};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 {r.md};
                background-color: {c.bg_primary};
            }}
            QPushButton {{
                background-color: {c.bg_secondary};
                color: {c.text_primary};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                padding: 8px 16px;
                min-width: 80px;
                font-weight: {t.medium};
                font-size: {t.body_size}px;
            }}
            QPushButton:hover {{
                background-color: {c.bg_tertiary};
                border: 1px solid {c.border_medium};
            }}
            QPushButton:pressed {{
                background-color: {c.bg_hover};
            }}
            QPushButton[default="true"] {{
                background-color: {c.primary};
                color: {c.on_primary};
                border: 1px solid {c.primary_dark};
            }}
            QPushButton[default="true"]:hover {{
                background-color: {c.primary_light};
                border: 1px solid {c.primary};
            }}
            QPushButton[default="true"]:pressed {{
                background-color: {c.primary_dark};
            }}
            QComboBox {{
                background-color: {c.bg_primary};
                color: {c.text_primary};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                padding: 4px 12px;
                min-width: 150px;
                font-size: {t.body_size}px;
            }}
            QComboBox:hover {{
                border: 1px solid {c.primary};
                background-color: {c.bg_secondary};
            }}
            QComboBox:focus {{
                border: 1px solid {c.primary};
            }}
            QComboBox::drop-down {{
                border: none;
            }}
            QComboBox::down-arrow {{
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 5px solid {c.primary};
            }}
            QComboBox QAbstractItemView {{
                background-color: {c.bg_primary};
                color: {c.text_primary};
                selection-background-color: {c.primary};
                selection-color: {c.on_primary};
            }}
            QSpinBox, QDoubleSpinBox {{
                background-color: {c.bg_primary};
                color: {c.text_primary};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                padding: 4px;
                min-width: 80px;
                font-size: {t.body_size}px;
            }}
            QSpinBox:hover, QDoubleSpinBox:hover {{
                border: 1px solid {c.primary};
                background-color: {c.bg_secondary};
            }}
            QSpinBox:focus, QDoubleSpinBox:focus {{
                border: 1px solid {c.primary};
                background-color: {c.bg_primary};
            }}
            QSpinBox::up-button, QDoubleSpinBox::up-button,
            QSpinBox::down-button, QDoubleSpinBox::down-button {{
                border: none;
                background-color: transparent;
                color: {c.primary};
            }}
            QCheckBox {{
                color: {c.text_primary};
                spacing: 8px;
                font-size: {t.body_size}px;
            }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border: 2px solid {c.border_medium};
                border-radius: {r.sm};
                background-color: {c.bg_primary};
            }}
            QCheckBox::indicator:hover {{
                border: 2px solid {c.primary};
                background-color: {c.bg_secondary};
            }}
            QCheckBox::indicator:checked {{
                background-color: {c.primary};
                border-color: {c.primary_dark};
            }}
            QCheckBox::indicator:checked:hover {{
                background-color: {c.primary_light};
            }}
            QRadioButton {{
                color: {c.text_primary};
                spacing: 8px;
                font-size: {t.body_size}px;
            }}
            QRadioButton::indicator {{
                width: 18px;
                height: 18px;
                border: 2px solid {c.border_medium};
                border-radius: 50%;
                background-color: {c.bg_primary};
            }}
            QRadioButton::indicator:hover {{
                border: 2px solid {c.primary};
                background-color: {c.bg_secondary};
            }}
            QRadioButton::indicator:checked {{
                background-color: {c.primary};
                border-color: {c.primary_dark};
            }}
            QTextEdit, QPlainTextEdit {{
                background-color: {c.bg_primary};
                color: {c.text_primary};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                padding: 8px;
                font-size: {t.body_size}px;
            }}
            QTextEdit:hover, QPlainTextEdit:hover {{
                border: 1px solid {c.primary};
            }}
            QTextEdit:focus, QPlainTextEdit:focus {{
                border: 1px solid {c.primary};
                background-color: {c.bg_primary};
            }}
            QListWidget {{
                background-color: {c.bg_primary};
                color: {c.text_primary};
                border: 1px solid {c.border_light};
                border-radius: {r.lg};
                font-size: {t.body_size}px;
            }}
            QListWidget::item {{
                padding: 4px 8px;
            }}
            QListWidget::item:hover {{
                background-color: {c.bg_secondary};
            }}
            QListWidget::item:selected {{
                background-color: {c.selected_overlay};
                color: {c.primary};
            }}
            QScrollArea {{
                background-color: transparent;
                border: none;
            }}
            QSlider::groove:horizontal {{
                height: 6px;
                background-color: {c.border_light};
                border-radius: {r.sm};
            }}
            QSlider::handle:horizontal {{
                width: 16px;
                background-color: {c.primary};
                border-radius: {r.md};
                margin: -5px 0;
            }}
            QSlider::handle:horizontal:hover {{
                background-color: {c.primary_light};
            }}
            QSlider::handle:horizontal:pressed {{
                background-color: {c.primary_dark};
            }}
        """)

    def _on_run(self) -> None:
        """Accept dialog with current parameters."""
        params = self.get_parameters()
        self._logger.info(f"Dialog accepted with parameters: {params}")
        self.accept()

    def _validate_parameters(self) -> bool:
        """Validate parameters before running. Override in subclasses."""
        return True

    def _show_help(self) -> None:
        """Show help dialog with mathematical description."""
        help_text = self._get_help_text()

        help_dialog = QMessageBox(self)
        help_dialog.setWindowTitle(_("{0} - Help").format(self.windowTitle()))
        help_dialog.setText(help_text)
        help_dialog.setIcon(QMessageBox.Icon.Information)
        help_dialog.exec()

    def _get_help_text(self) -> str:
        """Get help text for the analysis. Override in subclasses."""
        return _("No help available for this analysis.")

    def get_parameters(self) -> dict[str, Any]:
        """Get current parameters."""
        return self._parameters.copy()

    def add_parameter_group(self, title: str) -> QGroupBox:
        """Add a parameter group box.

        Subclasses create their own layout on the returned group.
        """
        group = QGroupBox(title)
        self._content_layout.addWidget(group)
        return group

    def add_form_group(self, title: str, labels: list[str], widgets: list[QWidget]) -> QGroupBox:
        """Add a form-style parameter group."""
        group = QGroupBox(title)
        layout = QFormLayout(group)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        for label, widget in zip(labels, widgets, strict=False):
            layout.addRow(label, widget)

        group.setLayout(layout)
        self._content_layout.addWidget(group)
        return group


class PCADialog(BaseAnalysisDialog):
    """
    Principal Component Analysis Configuration Dialog.

    Mathematical Background:
        PCA finds orthogonal axes that maximize variance:

        Given data matrix X ∈ ℝ^(n×p):

        1. Center data: Z = X - μ, where μ_j = (1/n) Σᵢ x_ij

        2. Compute covariance: C = (1/(n-1)) Z^T Z ∈ ℝ^(p×p)

        3. Eigendecomposition: C v_j = λ_j v_j

        4. Project: PC_scores = Z @ V

        Variance explained by PC_j: r²_j = λ_j / Σλ_i

    Parameters:
        n_components: Number of principal components (default: 2)
        method: Correlation vs. covariance matrix
        scaling: Standardize variables before PCA
        rotation: Varimax rotation option
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Principal Component Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        """Setup PCA-specific parameters."""
        # Method selection
        method_group = self.add_parameter_group(_("Analysis Method"))
        method_layout = QVBoxLayout(method_group)

        self._method_combo = QComboBox()
        self._method_combo.addItems(
            [_("Correlation Matrix (Standardize)"), _("Covariance Matrix (Center only)"), _("SPCS (Specialized)")]
        )
        method_layout.addWidget(QLabel(_("Similarity Matrix:")))
        method_layout.addWidget(self._method_combo)

        # Number of components
        components_group = self.add_parameter_group(_("Components"))
        components_layout = QVBoxLayout(components_group)

        self._n_components_spin = QSpinBox()
        self._n_components_spin.setRange(2, 100)
        self._n_components_spin.setValue(3)
        self._n_components_spin.setPrefix(_("Number of components: "))

        self._min_variance_spin = QDoubleSpinBox()
        self._min_variance_spin.setRange(0, 100)
        self._min_variance_spin.setValue(5.0)
        self._min_variance_spin.setSuffix(" %")
        self._min_variance_spin.setPrefix(_("Minimum variance: "))

        components_layout.addWidget(self._n_components_spin)
        components_layout.addWidget(self._min_variance_spin)

        # Display options
        display_group = self.add_parameter_group(_("Display Options"))
        display_layout = QVBoxLayout(display_group)

        self._show_loadings_check = QCheckBox(_("Show loadings table"))
        self._show_loadings_check.setChecked(True)
        display_layout.addWidget(self._show_loadings_check)

        self._show_scores_check = QCheckBox(_("Show scores table"))
        self._show_scores_check.setChecked(True)
        display_layout.addWidget(self._show_scores_check)

        self._show_scree_check = QCheckBox(_("Show scree plot"))
        self._show_scree_check.setChecked(True)
        display_layout.addWidget(self._show_scree_check)

        self._show_biplot_check = QCheckBox(_("Show biplot"))
        display_layout.addWidget(self._show_biplot_check)

        # Biplot options (enabled when biplot is checked)
        biplot_layout = QHBoxLayout()
        biplot_layout.addWidget(QLabel(_("Scaling factor:")))
        self._biplot_scale_spin = QDoubleSpinBox()
        self._biplot_scale_spin.setRange(0.1, 10.0)
        self._biplot_scale_spin.setValue(1.0)
        self._biplot_scale_spin.setSingleStep(0.1)
        biplot_layout.addWidget(self._biplot_scale_spin)
        biplot_layout.addStretch()
        display_layout.addLayout(biplot_layout)

        # Advanced options
        advanced_group = self.add_parameter_group(_("Advanced Options"))
        advanced_layout = QVBoxLayout(advanced_group)

        # A "Use correlation matrix" checkbox used to sit here, kept in step
        # with the Similarity Matrix combo by _on_method_changed. get_parameters
        # never read it -- it reads the combo -- so unticking the checkbox did
        # nothing at all while looking like it should. The combo already states
        # the choice (Correlation / Covariance / SPCS) and is what reaches the
        # engine, so the mirror went rather than being wired up in parallel.
        self._impute_missing_check = QCheckBox(_("Impute missing values (pairwise deletion)"))
        advanced_layout.addWidget(self._impute_missing_check)

        self._parallel_check = QCheckBox(_("Use parallel computation"))
        self._parallel_check.setChecked(True)
        advanced_layout.addWidget(self._parallel_check)

    def get_parameters(self) -> dict[str, Any]:
        """Get PCA parameters."""
        method_index = self._method_combo.currentIndex()
        if method_index == 0:
            method = "correlation"
        elif method_index == 1:
            method = "covariance"
        else:
            # SPCS (Specialized) falls back to covariance PCA
            method = "covariance"

        self._parameters = {
            "n_components": self._n_components_spin.value(),
            "method": method,
            "min_variance": self._min_variance_spin.value() / 100.0,
            "show_loadings": self._show_loadings_check.isChecked(),
            "show_scores": self._show_scores_check.isChecked(),
            "show_scree": self._show_scree_check.isChecked(),
            "show_biplot": self._show_biplot_check.isChecked(),
            "biplot_scale": self._biplot_scale_spin.value(),
            "impute_missing": self._impute_missing_check.isChecked(),
            "parallel": self._parallel_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return f"""
<h2>{_("Principal Component Analysis (PCA)")}</h2>

<p>{_("PCA is a dimension reduction technique that finds orthogonal axes (maximum variance directions) in multidimensional data.")}</p>

<h3>{_("Mathematical Formulation:")}</h3>

<p>{_("Given data matrix")} X ∈ ℝ<sup>n×p</sup>:</p>

<ol>
<li><b>{_("Centering")}:</b> Z = X - μ, {_("where")} μ<sub>j</sub> = (1/n) Σ<sub>i</sub> x<sub>ij</sub></li>
<li><b>{_("Covariance")}:</b> C = (1/(n-1)) Z<sup>T</sup> Z</li>
<li><b>{_("Eigendecomposition")}:</b> C v<sub>j</sub> = λ<sub>j</sub> v<sub>j</sub></li>
<li><b>{_("Project")}:</b> PC_scores = Z @ [v<sub>1</sub>, v<sub>2</sub>, ...]</li>
</ol>

<h3>{_("Parameters:")}</h3>
<ul>
<li><b>{_("Correlation vs. Covariance: Use correlation for standardized data")}</b></li>
<li><b>{_("Components: Number of PCs to retain")}</b></li>
<li><b>{_("Minimum variance: Eigenvalue threshold")}</b></li>
</ul>

<h3>{_("Interpretation:")}</h3>
<p>{_("PC1 captures the direction of maximum variance, PC2 the second most, etc.")}</p>
        """


class PCoADialog(BaseAnalysisDialog):
    """
    Principal Coordinate Analysis Configuration Dialog.

    Mathematical Background:
        PCoA is a metric MDS technique that finds coordinates
        that best represent a given distance matrix.

        Given distance matrix D ∈ ℝ^(n×n):

        1. Square distances: D²

        2. Gower centering: B = -½ J D² J
           where J = I - (1/n)11^T

        3. Eigen-decomposition: B = U Λ U^T

        4. Coordinates: X = U Λ^(1/2)

        For non-Euclidean distances, negative eigenvalues
        may occur - these can be set aside or corrected.

    Parameters:
        metric: Distance metric (Bray-Curtis, Jaccard, Euclidean, etc.)
        n_components: Number of coordinates (default: 2)
        correction: Negative eigenvalue correction method
    """

    DISTANCE_METRICS = [
        "Bray-Curtis",
        "Jaccard",
        "Euclidean",
        "Manhattan",
        "Canberra",
        "Sorensen",
        "Kulczynski",
        "Hamming",
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Principal Coordinate Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        """Setup PCoA-specific parameters."""
        # Distance metric
        metric_group = self.add_parameter_group(_("Distance Metric"))
        metric_layout = QVBoxLayout(metric_group)

        self._metric_combo = QComboBox()
        self._metric_combo.addItems(self.DISTANCE_METRICS)
        self._metric_combo.setCurrentText("Bray-Curtis")
        metric_layout.addWidget(QLabel(_("Distance measure:")))
        metric_layout.addWidget(self._metric_combo)

        metric_help = QLabel(
            "Bray-Curtis: Good for abundance data\nJaccard: Presence/absence data\nEuclidean: Continuous variables"
        )
        # The help text is secondary content, so it takes the theme's
        # secondary-text role.  The old literal "#95A5A6" measured 2.56:1
        # on the light background -- below the 4.5:1 requirement.
        c_help = get_palette(self._is_dark_theme)
        metric_help.setStyleSheet(f"color: {c_help.text_secondary}; font-size: 11px;")
        metric_layout.addWidget(metric_help)

        # Number of components
        components_group = self.add_parameter_group(_("Coordinates"))
        components_layout = QVBoxLayout(components_group)

        self._n_components_spin = QSpinBox()
        self._n_components_spin.setRange(2, 50)
        self._n_components_spin.setValue(3)
        self._n_components_spin.setPrefix(_("Number of coordinates: "))
        components_layout.addWidget(self._n_components_spin)

        # Eigenvalue correction
        correction_group = self.add_parameter_group(_("Negative Eigenvalue Handling"))
        correction_layout = QVBoxLayout(correction_group)

        self._correction_group = QButtonGroup()

        self._correction_none = QRadioButton(_("Keep all eigenvalues (may produce complex coordinates)"))
        self._correction_none.setChecked(True)
        self._correction_group.addButton(self._correction_none, 0)
        correction_layout.addWidget(self._correction_none)

        self._correction_wc = QRadioButton(_("Wickoff correction (add constant to squared distances)"))
        self._correction_group.addButton(self._correction_wc, 1)
        correction_layout.addWidget(self._correction_wc)

        self._correction_torg = QRadioButton(_("Torgerson correction (approximate Euclidean)"))
        self._correction_group.addButton(self._correction_torg, 2)
        correction_layout.addWidget(self._correction_torg)

        self._correction_majorization = QRadioButton(_("Classical MDS with majorization"))
        self._correction_group.addButton(self._correction_majorization, 3)
        correction_layout.addWidget(self._correction_majorization)

        # Display options
        display_group = self.add_parameter_group(_("Display"))
        display_layout = QVBoxLayout(display_group)

        self._show_eigenvalues_check = QCheckBox(_("Show eigenvalues"))
        self._show_eigenvalues_check.setChecked(True)
        display_layout.addWidget(self._show_eigenvalues_check)

        self._show_vectors_check = QCheckBox(_("Show distance vectors"))
        display_layout.addWidget(self._show_vectors_check)

    def get_parameters(self) -> dict[str, Any]:
        """Get PCoA parameters."""
        corrections = ["none", "wickoff", "torgerson", "majorization"]

        self._parameters = {
            "metric": self._metric_combo.currentText().lower().replace("-", "_"),
            "n_components": self._n_components_spin.value(),
            "correction": corrections[self._correction_group.checkedId()],
            "show_eigenvalues": self._show_eigenvalues_check.isChecked(),
            "show_vectors": self._show_vectors_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return f"""
<h2>{_("Principal Coordinate Analysis (PCoA)")}</h2>

<p>{_("PCoA (also called Classical MDS) finds coordinates that represent a given distance matrix as accurately as possible in lower dimensions.")}</p>

<h3>{_("Mathematical Formulation:")}</h3>

<p>{_("Given distance matrix")} D ∈ ℝ<sup>n×n</sup>:</p>

<ol>
<li><b>{_("Square")}:</b> D² ({_("element-wise")})</li>
<li><b>{_("Gower centering")}:</b> B = -½ J D² J, {_("where")} J = I - (1/n)11<sup>T</sup></li>
<li><b>{_("Eigen-decomposition")}:</b> B = U Λ U<sup>T</sup></li>
<li><b>{_("Coordinates")}:</b> X = U Λ<sup>1/2</sup></li>
</ol>

<h3>{_("Negative Eigenvalues:")}</h3>
<p>{_("Non-Euclidean distances may produce negative eigenvalues.")}</p>
        """


class NMDSOptionsDialog(BaseAnalysisDialog):
    """
    Non-metric Multidimensional Scaling Configuration Dialog.

    Mathematical Background:
        NMDS finds a low-dimensional representation that preserves
        the rank order of distances, minimizing stress:

        Stress = √(Σ(d_ij - d̂_ij)² / Σd_ij²)

        where d_ij is original distance, d̂_ij is ordination distance.

        Algorithm: SMACOF (Scaling by MAjorizing a COmplicated Function)

        Uses iterative majorization to minimize stress,
        typically with 500+ random restarts to avoid local minima.

    Parameters:
        metric: Distance metric
        n_dimensions: Ordination dimensions (2-3)
        n_restarts: Random restarts for global optimum
        max_iterations: Maximum iterations per run
        stress_tolerance: Convergence threshold
    """

    DISTANCE_METRICS = ["Bray-Curtis", "Jaccard", "Euclidean", "Manhattan", "Canberra", "Chi-square", "Wisconsin"]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Non-metric MDS (NMDS)"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        """Setup NMDS-specific parameters."""
        # Distance metric
        metric_group = self.add_parameter_group(_("Dissimilarity Index"))
        metric_layout = QVBoxLayout(metric_group)

        self._metric_combo = QComboBox()
        self._metric_combo.addItems(self.DISTANCE_METRICS)
        self._metric_combo.setCurrentText("Bray-Curtis")
        metric_layout.addWidget(QLabel(_("Distance measure:")))
        metric_layout.addWidget(self._metric_combo)

        # Dimensions
        dims_group = self.add_parameter_group(_("Ordination Dimensions"))
        dims_layout = QVBoxLayout(dims_group)

        self._n_dims_spin = QSpinBox()
        self._n_dims_spin.setRange(2, 4)
        self._n_dims_spin.setValue(2)
        self._n_dims_spin.setPrefix(_("Dimensions: "))
        dims_layout.addWidget(self._n_dims_spin)

        dims_layout.addWidget(QLabel(_("2D: Best for visualization\n3D: May reveal additional structure")))

        # Optimization
        opt_group = self.add_parameter_group(_("Optimization"))
        opt_layout = QVBoxLayout(opt_group)

        self._n_restarts_spin = QSpinBox()
        self._n_restarts_spin.setRange(1, 100)
        self._n_restarts_spin.setValue(20)
        self._n_restarts_spin.setPrefix(_("Random restarts: "))
        opt_layout.addWidget(self._n_restarts_spin)

        self._max_iter_spin = QSpinBox()
        self._max_iter_spin.setRange(100, 10000)
        self._max_iter_spin.setValue(500)
        self._max_iter_spin.setPrefix(_("Max iterations: "))
        opt_layout.addWidget(self._max_iter_spin)

        self._tolerance_spin = QDoubleSpinBox()
        self._tolerance_spin.setRange(0.0001, 0.1)
        self._tolerance_spin.setValue(0.001)
        self._tolerance_spin.setDecimals(4)
        self._tolerance_spin.setPrefix(_("Convergence tolerance: "))
        opt_layout.addWidget(self._tolerance_spin)

        # Display
        display_group = self.add_parameter_group(_("Display"))
        display_layout = QVBoxLayout(display_group)

        self._show_stress_check = QCheckBox(_("Show stress plot"))
        self._show_stress_check.setChecked(True)
        display_layout.addWidget(self._show_stress_check)

        self._show_shepard_check = QCheckBox(_("Show Shepard diagram"))
        display_layout.addWidget(self._show_shepard_check)

        self._show_points_check = QCheckBox(_("Show points with labels"))
        display_layout.addWidget(self._show_points_check)

        self._show_confidence_check = QCheckBox(_("Show 95% confidence ellipses"))
        display_layout.addWidget(self._show_confidence_check)

    def get_parameters(self) -> dict[str, Any]:
        """Get NMDS parameters."""
        self._parameters = {
            "metric": self._metric_combo.currentText().lower().replace("-", "_"),
            "n_dimensions": self._n_dims_spin.value(),
            "n_restarts": self._n_restarts_spin.value(),
            "max_iterations": self._max_iter_spin.value(),
            "tolerance": self._tolerance_spin.value(),
            "show_stress": self._show_stress_check.isChecked(),
            "show_shepard": self._show_shepard_check.isChecked(),
            "show_points": self._show_points_check.isChecked(),
            "show_confidence": self._show_confidence_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return f"""
<h2>{_("Non-metric Multidimensional Scaling (NMDS)")}</h2>

<p>{_("NMDS is an ordination technique that finds coordinates preserving the rank order of distances.")}</p>

<h3>{_("Mathematical Formulation:")}</h3>

<p>{_("The stress function measures rank distortion:")}</p>
<p>Stress = √(Σ(d̂<sub>ij</sub> - d<sub>ij</sub>)² / Σd<sub>ij</sub>²)</p>

<h3>{_("Algorithm (SMACOF):")}</h3>
<ol>
<li>{_("Initialize random configuration")}</li>
<li>{_("Compute distances in current configuration")}</li>
<li>{_("Apply monotone regression to get disparities")}</li>
<li>{_("Find optimal configuration for disparities")}</li>
<li>{_("Repeat until convergence")}</li>
</ol>

<h3>{_("Interpretation:")}</h3>
<ul>
<li>{_("Stress < 0.05: Excellent")}</li>
<li>{_("Stress < 0.10: Good")}</li>
<li>{_("Stress < 0.15: Acceptable")}</li>
<li>{_("Stress > 0.20: Poor")}</li>
</ul>
        """


class DiversityDialog(BaseAnalysisDialog):
    """
    Biodiversity Analysis Configuration Dialog.

    Mathematical Background:
        Diversity indices quantify species richness and evenness.

        Species Richness: S = number of species

        Shannon Index: H' = -Σ p_i ln(p_i)

        Simpson Index: D = 1 - Σ p_i²

        Fisher's Alpha: Solves N = α ln(1 + N/α)

        where p_i = n_i / N is proportion of species i

    Parameters:
        sample_name: Sample identifier
        indices: Which diversity indices to plot. The engine always
            computes every index, so this is applied by the caller
            (``MainWindow._select_diversity_indices``) just before the
            plot, not passed to the analyser.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Biodiversity Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        """Setup diversity analysis parameters."""
        # Sample selection
        sample_group = self.add_parameter_group(_("Sample"))
        sample_layout = QVBoxLayout(sample_group)

        self._sample_name_edit = QLineEdit()
        self._sample_name_edit.setPlaceholderText(_("Enter sample name..."))
        sample_layout.addWidget(QLabel(_("Sample name:")))
        sample_layout.addWidget(self._sample_name_edit)

        # Diversity indices
        indices_group = self.add_parameter_group(_("Diversity Indices"))
        indices_layout = QVBoxLayout(indices_group)

        self._richness_check = QCheckBox(_("Species Richness (S)"))
        self._richness_check.setChecked(True)
        indices_layout.addWidget(self._richness_check)

        self._shannon_check = QCheckBox(_("Shannon Index (H')"))
        self._shannon_check.setChecked(True)
        indices_layout.addWidget(self._shannon_check)

        self._simpson_check = QCheckBox(_("Simpson Index (1-D)"))
        self._simpson_check.setChecked(True)
        indices_layout.addWidget(self._simpson_check)

        self._fisher_check = QCheckBox(_("Fisher's Alpha"))
        self._fisher_check.setChecked(True)
        indices_layout.addWidget(self._fisher_check)

        self._chao_check = QCheckBox(_("Chao1 Richness Estimator"))
        indices_layout.addWidget(self._chao_check)

        self._evenness_check = QCheckBox(_("Pielou's Evenness (J')"))
        indices_layout.addWidget(self._evenness_check)

        # NOTE: this dialog once also offered a Shannon log base, bootstrap
        # confidence intervals (iterations + level) and a bar/radar chart
        # toggle. None of them reached the analysis:
        # ``StatisticsController.analyze_diversity`` and
        # ``ecology.compute_diversity_indices`` take only (abundances,
        # sample_name), always compute Shannon with the natural log and no
        # CIs, and ``InteractivePlotCanvas.plot_diversity_summary`` only
        # ever draws a bar chart. They were collected by
        # ``get_parameters()`` and silently dropped by the caller, so they
        # are removed here instead of being left in the UI as dead
        # controls (same treatment as ``BetaDiversityDialog``'s transform /
        # pairwise toggles). The six index checkboxes above ARE honoured:
        # the main window restricts the plotted indices to them.

    def get_parameters(self) -> dict[str, Any]:
        """Get diversity analysis parameters."""
        self._parameters = {
            "sample_name": self._sample_name_edit.text(),
            "richness": self._richness_check.isChecked(),
            "shannon": self._shannon_check.isChecked(),
            "simpson": self._simpson_check.isChecked(),
            "fisher": self._fisher_check.isChecked(),
            "chao1": self._chao_check.isChecked(),
            "evenness": self._evenness_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return f"""
<h2>{_("Biodiversity Analysis")}</h2>

<p>{_("Biodiversity indices quantify species richness and evenness in ecological communities.")}</p>

<h3>{_("Common Indices:")}</h3>
<ul>
<li><b>{_("Species Richness (S):")}</b> S = {_("number of observed species")}</li>
<li><b>{_("Shannon Index (H'):")}</b> H' = -Σ p<sub>i</sub> ln(p<sub>i</sub>), {_("where")} p<sub>i</sub> = n<sub>i</sub> / N</li>
<li><b>{_("Simpson Index (1-D):")}</b> D = 1 - Σ p<sub>i</sub>²</li>
<li><b>{_("Fisher's Alpha:")}</b> S = α ln(1 + N/α)</li>
<li><b>{_("Chao1 Estimator:")}</b> S<sub>Chao1</sub> = S<sub>obs</sub> + f₁² / (2f₂)</li>
</ul>

<h3>{_("Interpretation:")}</h3>
<p>{_("Higher values generally indicate greater diversity. Compare across samples to assess patterns.")}</p>
        """


class RarefactionDialog(BaseAnalysisDialog):
    """
    Rarefaction Curve Configuration Dialog.

    Mathematical Background:
        Rarefaction standardizes samples to common size,
        accounting for sampling effort differences.

        Expected species at n individuals:<br/>
        E(S_n) = Σ[1 - C(N-n_i, n) / C(N, n)]

        where N = total individuals, n_i = individuals of species i

    Parameters:
        sample_names: Samples to include
        max_individuals: Maximum to rarefy to
        confidence: Show confidence intervals
    """

    def __init__(self, parent: QWidget | None = None, sample_names: list[str] | None = None) -> None:
        self._sample_names = sample_names or []
        super().__init__(_("Rarefaction Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        """Setup rarefaction parameters."""
        # Sample selection
        sample_group = self.add_parameter_group(_("Select Samples"))
        sample_layout = QVBoxLayout(sample_group)

        self._sample_list = QListWidget()
        self._sample_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        if self._sample_names:
            self._sample_list.addItems(self._sample_names)
        else:
            self._sample_list.addItems([_("Sample 1")])
        sample_layout.addWidget(self._sample_list)

        # Settings
        settings_group = self.add_parameter_group(_("Settings"))
        settings_layout = QVBoxLayout(settings_group)

        self._max_n_spin = QSpinBox()
        self._max_n_spin.setRange(10, 10000)
        self._max_n_spin.setValue(100)
        self._max_n_spin.setPrefix(_("Maximum individuals: "))
        settings_layout.addWidget(self._max_n_spin)

        self._step_spin = QSpinBox()
        self._step_spin.setRange(1, 100)
        self._step_spin.setValue(5)
        self._step_spin.setPrefix(_("Step size: "))
        settings_layout.addWidget(self._step_spin)

        self._ci_check = QCheckBox(_("Show 95% confidence intervals"))
        self._ci_check.setChecked(True)
        settings_layout.addWidget(self._ci_check)

        # Display
        display_group = self.add_parameter_group(_("Display"))
        display_layout = QVBoxLayout(display_group)

        self._separate_plots_check = QCheckBox(_("Separate plots per sample"))
        display_layout.addWidget(self._separate_plots_check)

        self._grid_check = QCheckBox(_("Show grid"))
        display_layout.addWidget(self._grid_check)
        self._grid_check.setChecked(True)

    def get_parameters(self) -> dict[str, Any]:
        """Get rarefaction parameters."""
        selected = [item.text() for item in self._sample_list.selectedItems()]

        self._parameters = {
            "samples": selected,
            "max_n": self._max_n_spin.value(),
            "step": self._step_spin.value(),
            "confidence_intervals": self._ci_check.isChecked(),
            "separate_plots": self._separate_plots_check.isChecked(),
            "grid": self._grid_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return f"""
<h2>{_("Rarefaction Analysis")}</h2>

<p>{_("Rarefaction standardizes species counts to a common sampling effort.")}</p>

<h3>{_("Mathematical Formulation:")}</h3>

<p>{_("Expected species at n individuals:")}</p>
<p>E(S<sub>n</sub>) = Σ<sub>i=1</sub><sup>S</sup> [1 - C(N-n<sub>i</sub>, n) / C(N, n)]</p>

<p>{_("where")}:</p>
<ul>
<li>N = {_("total individuals in sample")}</li>
<li>n<sub>i</sub> = {_("individuals of species")} i</li>
<li>C(a, b) = {_("binomial coefficient")}</li>
</ul>

<h3>{_("Interpretation:")}</h3>
<p>{_("Rarefaction curves that plateau indicate adequate sampling.")}</p>
        """


class ImportDialog(QDialog):
    """
    Data Import Configuration Dialog.

    Configures data import from various file formats
    with preview and validation.

    Signals:
        dataImported: Emitted with (data, metadata) when import succeeds
    """

    dataImported = pyqtSignal(object, dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._is_dark_theme = False

        self.setWindowTitle(_("Import Data"))
        self.setMinimumSize(600, 500)
        self.setModal(True)

        self._setup_ui()

    def setDarkTheme(self, is_dark: bool) -> None:
        """Set dark/light theme."""
        self._is_dark_theme = is_dark
        from config.design_system import get_palette

        c = get_palette(is_dark)
        self.setStyleSheet(f"QDialog {{ background-color: {c.bg_primary}; }}")

    def _setup_ui(self) -> None:
        """Setup import dialog UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)

        # File selection
        file_group = QGroupBox(_("File Selection"))
        file_layout = QVBoxLayout(file_group)

        file_select_layout = QHBoxLayout()
        self._file_path_edit = QLineEdit()
        self._file_path_edit.setPlaceholderText(_("Select file..."))
        file_select_layout.addWidget(self._file_path_edit)

        browse_btn = QPushButton(_("Browse..."))
        browse_btn.setAutoDefault(False)
        browse_btn.clicked.connect(self._browse_file)
        file_select_layout.addWidget(browse_btn)
        file_layout.addLayout(file_select_layout)

        self._format_combo = QComboBox()
        self._format_combo.addItems(
            [_("CSV (Comma Separated)"), _("CSV (Tab Separated)"), _("Text (Space Separated)"), _("Excel (.xlsx)")]
        )
        file_layout.addWidget(QLabel(_("File format:")))
        file_layout.addWidget(self._format_combo)

        layout.addWidget(file_group)

        # Options
        options_group = QGroupBox(_("Import Options"))
        options_layout = QGridLayout(options_group)

        self._header_check = QCheckBox(_("First row contains headers"))
        self._header_check.setChecked(True)
        options_layout.addWidget(self._header_check, 0, 0)

        self._row_labels_check = QCheckBox(_("First column contains row labels"))
        self._row_labels_check.setChecked(True)
        options_layout.addWidget(self._row_labels_check, 0, 1)

        self._skip_rows_spin = QSpinBox()
        self._skip_rows_spin.setRange(0, 100)
        self._skip_rows_spin.setValue(0)
        options_layout.addWidget(QLabel(_("Rows to skip:")), 1, 0)
        options_layout.addWidget(self._skip_rows_spin, 1, 1)

        self._na_values_edit = QLineEdit()
        self._na_values_edit.setPlaceholderText(_("NA, NaN, -, empty"))
        options_layout.addWidget(QLabel(_("NA values:")), 2, 0)
        options_layout.addWidget(self._na_values_edit, 2, 1)

        layout.addWidget(options_group)

        # Preview
        preview_group = QGroupBox(_("Data Preview"))
        preview_layout = QVBoxLayout(preview_group)

        self._preview_text = QTextEdit()
        self._preview_text.setReadOnly(True)
        self._preview_text.setMaximumHeight(150)
        preview_layout.addWidget(self._preview_text)

        layout.addWidget(preview_group)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        cancel_btn = QPushButton(_("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)

        import_btn = QPushButton(_("Import"))
        import_btn.setDefault(True)
        import_btn.clicked.connect(self._import_data)
        button_layout.addWidget(import_btn)

        layout.addLayout(button_layout)

    def _browse_file(self) -> None:
        """Browse for file."""
        from PyQt6.QtWidgets import QFileDialog

        filepath, _ext = QFileDialog.getOpenFileName(
            self, _("Select Data File"), "", _("Data Files (*.csv *.txt *.xlsx);;All Files (*)")
        )

        if filepath:
            self._file_path_edit.setText(filepath)
            self._load_preview()

    def _load_preview(self) -> None:
        """Load file preview."""
        filepath = self._file_path_edit.text()
        if not filepath:
            return

        try:
            try:
                import pandas as pd
            except ImportError:
                self._preview_text.setText(_("pandas is required for data preview. Install with: pip install pandas"))
                return

            fmt_index = self._format_combo.currentIndex()
            if fmt_index == 3:  # Excel
                df = pd.read_excel(filepath, nrows=5)
            else:
                if fmt_index == 0:
                    delimiter = ","
                elif fmt_index == 1:
                    delimiter = "\t"
                else:
                    delimiter = " "
                df = pd.read_csv(filepath, delimiter=delimiter, nrows=5)
            self._preview_text.setText(df.head().to_string())
        except Exception as e:
            self._preview_text.setText(_("Error loading preview:\n{0}").format(str(e)))

    def _import_data(self) -> None:
        """Import data from file."""
        filepath = self._file_path_edit.text()
        if not filepath:
            QMessageBox.warning(self, _("No File"), _("Please select a file to import."))
            return

        try:
            try:
                import pandas as pd
            except ImportError:
                QMessageBox.critical(
                    self, _("Import Error"), _("pandas is required for data import. Install with: pip install pandas")
                )
                return
            from utils.csv_io import coerce_numeric_frame, detect_label_column, read_csv_with_fallback

            na_values = [v.strip() for v in self._na_values_edit.text().split(",")]
            if not na_values or na_values == [""]:
                na_values = ["NA", "NaN", "-", ""]

            skip_n = self._skip_rows_spin.value()
            has_header = self._header_check.isChecked()

            # skiprows=N (int) means "skip every Nth row", not "skip first N rows".
            # Use list to skip the first N rows explicitly.
            if skip_n > 0:
                if has_header:
                    # Keep header (row 0), skip N data rows after it
                    skip = list(range(1, skip_n + 1))
                else:
                    # No header, skip first N rows
                    skip = list(range(skip_n))
            else:
                skip = None

            fmt_index = self._format_combo.currentIndex()
            if fmt_index == 3:  # Excel
                df = pd.read_excel(
                    filepath,
                    sheet_name=0,
                    header=0 if has_header else None,
                    index_col=0 if self._row_labels_check.isChecked() else False,
                    skiprows=skip,
                    na_values=na_values,
                )
            else:
                if fmt_index == 0:
                    delimiter = ","
                elif fmt_index == 1:
                    delimiter = "\t"
                else:
                    delimiter = " "
                # Same encoding fallback as the menu import and drag-and-drop:
                # a CP936 file from Chinese-locale Excel raises here otherwise,
                # while loading fine through the other two entry points.
                df, _encoding = read_csv_with_fallback(
                    filepath,
                    delimiter=delimiter,
                    header=0 if has_header else None,
                    index_col=0 if self._row_labels_check.isChecked() else False,
                    skiprows=skip,
                    na_values=na_values,
                )

            # A text identifier column is the first thing a spreadsheet has, and
            # ``df.values.astype(float)`` used to die on it with "could not
            # convert string to float" -- an error the user cannot act on, for a
            # file the menu import loads happily because it detects the label
            # column.  Apply the same rule when the checkbox is off, then report
            # any remaining text column instead of raising a raw numpy error.
            if not self._row_labels_check.isChecked() and df.shape[1] > 1 and detect_label_column(df):
                df = df.set_index(df.columns[0])
            data, text_columns = coerce_numeric_frame(df)
            if text_columns:
                raise ValueError(
                    _(
                        "These columns hold no numbers: {0}. Tick 'first column contains row labels' "
                        "or check the column delimiter."
                    ).format(", ".join(text_columns))
                )
            row_labels = list(df.index.astype(str))
            col_labels = list(df.columns.astype(str))

            metadata = {"row_labels": row_labels, "col_labels": col_labels}

            self.dataImported.emit(data, metadata)
            self.accept()

        except Exception as e:
            QMessageBox.critical(self, _("Import Error"), _("Failed to import data:\n{0}").format(str(e)))


class SimperDialog(BaseAnalysisDialog):
    """SIMPER analysis configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("SIMPER", parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        metric_group = self.add_parameter_group(_("Distance Metric"))
        metric_layout = QVBoxLayout(metric_group)
        self._metric_combo = QComboBox()
        self._metric_combo.addItems(["Bray-Curtis", "Euclidean", "Jaccard"])
        metric_layout.addWidget(QLabel(_("Distance measure:")))
        metric_layout.addWidget(self._metric_combo)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "metric": self._metric_combo.currentText().lower().replace("-", "_"),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "SIMPER decomposes Bray-Curtis dissimilarity to identify which variables contribute most to between-group differences."
        )


class UnivariateDialog(BaseAnalysisDialog):
    """Univariate statistics configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Univariate Statistics"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        test_group = self.add_parameter_group(_("Test Type"))
        test_layout = QVBoxLayout(test_group)
        self._test_group = QButtonGroup()
        tests = [
            (_("Summary Statistics"), 0),
            (_("Normality Test (Shapiro-Wilk)"), 1),
            (_("t-test (2 groups)"), 2),
            (_("One-way ANOVA (3+ groups)"), 3),
            (_("Kruskal-Wallis (non-parametric)"), 4),
        ]
        for text, idx in tests:
            rb = QRadioButton(text)
            if idx == 0:
                rb.setChecked(True)
            self._test_group.addButton(rb, idx)
            test_layout.addWidget(rb)

    def set_pre_selected_test(self, test_index: int) -> None:
        """Pre-select a test type by index."""
        button = self._test_group.button(test_index)
        if button:
            button.setChecked(True)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {"test_type": self._test_group.checkedId()}
        return self._parameters

    def _get_help_text(self) -> str:
        return _("Choose the univariate statistical test to perform on each variable.")


class LDADialog(BaseAnalysisDialog):
    """LDA/CVA configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Linear Discriminant Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        comp_group = self.add_parameter_group(_("Components"))
        comp_layout = QVBoxLayout(comp_group)
        self._n_comp_spin = QSpinBox()
        self._n_comp_spin.setRange(2, 20)
        self._n_comp_spin.setValue(2)
        self._n_comp_spin.setPrefix(_("Number of LD axes: "))
        comp_layout.addWidget(self._n_comp_spin)

        # The previous "Cross-validation (leave-one-out)" checkbox
        # surfaced a ``cross_validate`` flag in ``get_parameters`` that
        # nothing downstream consumed: ``LDAAnalyzer.analyze`` (stats/lda.py)
        # and ``StatisticsController.analyze_lda`` both ignore this flag.
        # Showing it on the UI implied a behaviour the engine never had,
        # so it has been removed. A plain info label below keeps the
        # documentation in the dialog body.

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "n_components": self._n_comp_spin.value(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "LDA finds linear combinations that best separate known groups. CVA is equivalent to LDA when applied to MANOVA results."
        )


class ClusteringDialog(BaseAnalysisDialog):
    """Hierarchical clustering configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Hierarchical Clustering"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        method_group = self.add_parameter_group(_("Linkage Method"))
        method_layout = QVBoxLayout(method_group)
        self._method_combo = QComboBox()
        self._method_combo.addItems(["Ward", "Complete", "Average", "Single"])
        method_layout.addWidget(QLabel(_("Linkage:")))
        method_layout.addWidget(self._method_combo)

        metric_group = self.add_parameter_group(_("Distance Metric"))
        metric_layout = QVBoxLayout(metric_group)
        self._metric_combo = QComboBox()
        self._metric_combo.addItems(["Euclidean", "Bray-Curtis", "Jaccard", "Cityblock", "Canberra"])
        metric_layout.addWidget(self._metric_combo)

        n_group = self.add_parameter_group(_("Clusters"))
        n_layout = QVBoxLayout(n_group)
        self._n_clusters_spin = QSpinBox()
        self._n_clusters_spin.setRange(2, 20)
        self._n_clusters_spin.setValue(3)
        self._n_clusters_spin.setPrefix(_("Number of clusters: "))
        n_layout.addWidget(self._n_clusters_spin)

    def get_parameters(self) -> dict[str, Any]:
        # Map display names to scipy-compatible metric names.
        # All combo items are either single words (Euclidean, Jaccard, …)
        # or hyphenated (Bray-Curtis). ``lower().replace("-", "_")``
        # produces the correct scipy name in every case.
        metric = self._metric_combo.currentText().lower().replace("-", "_")
        self._parameters = {
            "method": self._method_combo.currentText().lower(),
            "metric": metric,
            "n_clusters": self._n_clusters_spin.value(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Hierarchical clustering groups similar samples together using agglomerative merging. Ward's method minimizes within-cluster variance."
        )


class CONISSDialog(BaseAnalysisDialog):
    """CONISS zonation configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("CONISS Zonation"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        zone_group = self.add_parameter_group(_("Zonation"))
        zone_layout = QVBoxLayout(zone_group)
        self._n_zones_spin = QSpinBox()
        self._n_zones_spin.setRange(2, 20)
        self._n_zones_spin.setValue(4)
        self._n_zones_spin.setPrefix(_("Number of zones: "))
        zone_layout.addWidget(self._n_zones_spin)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {"n_zones": self._n_zones_spin.value()}
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "CONISS performs constrained hierarchical clustering for stratigraphic data. Only adjacent levels can be merged, preserving stratigraphic order."
        )


class MarkovDialog(BaseAnalysisDialog):
    """Markov chain analysis configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Markov Chain Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        info_group = self.add_parameter_group(_("Input"))
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(
            QLabel(_("The analysis uses the first column of data as facies codes (integers starting from 0)."))
        )

        # ``MarkovAnalyzer.analyze`` (stratigraphy/markov.py) accepts
        # only ``sequence`` and ``facies_names``; everything else is
        # hard-coded inside the analyzer. The dialog therefore exposes
        # only the facies-name label, which is the one knob the user
        # actually controls.

        names_group = self.add_parameter_group(_("Facies Names"))
        names_layout = QVBoxLayout(names_group)
        self._facies_names_edit = QLineEdit()
        self._facies_names_edit.setPlaceholderText(_("Comma-separated names, e.g. Sandstone, Mudstone, Limestone"))
        names_layout.addWidget(QLabel(_("Facies names (one per distinct code, in code order):")))
        names_layout.addWidget(self._facies_names_edit)

    def get_parameters(self) -> dict[str, Any]:
        names_text = self._facies_names_edit.text().strip()
        facies_names: list[str] | None
        if names_text:
            facies_names = [n.strip() for n in names_text.split(",") if n.strip()]
        else:
            facies_names = None
        self._parameters = {
            "facies_names": facies_names,
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Tests whether vertical facies transitions follow a random sequence or exhibit first-order Markov dependency."
        )


class DirectionalDialog(BaseAnalysisDialog):
    """Directional statistics configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Directional Statistics"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        bins_group = self.add_parameter_group(_("Rose Diagram"))
        bins_layout = QVBoxLayout(bins_group)
        self._n_bins_spin = QSpinBox()
        self._n_bins_spin.setRange(4, 36)
        self._n_bins_spin.setValue(12)
        self._n_bins_spin.setPrefix(_("Number of bins: "))
        bins_layout.addWidget(self._n_bins_spin)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {"n_bins": self._n_bins_spin.value()}
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Computes circular statistics (mean direction, resultant length, Rayleigh test) and generates rose diagrams for directional data."
        )


class EFADialog(BaseAnalysisDialog):
    """Elliptic Fourier Analysis configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Elliptic Fourier Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        harm_group = self.add_parameter_group(_("Harmonics"))
        harm_layout = QVBoxLayout(harm_group)
        self._n_harm_spin = QSpinBox()
        self._n_harm_spin.setRange(1, 50)
        self._n_harm_spin.setValue(10)
        self._n_harm_spin.setPrefix(_("Number of harmonics: "))
        harm_layout.addWidget(self._n_harm_spin)

        pts_group = self.add_parameter_group(_("Resampling"))
        pts_layout = QVBoxLayout(pts_group)
        self._n_pts_spin = QSpinBox()
        self._n_pts_spin.setRange(50, 1000)
        self._n_pts_spin.setValue(200)
        self._n_pts_spin.setPrefix(_("Contour points: "))
        pts_layout.addWidget(self._n_pts_spin)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "n_harmonics": self._n_harm_spin.value(),
            "n_points": self._n_pts_spin.value(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "EFA decomposes closed contours into elliptic Fourier functions. Each harmonic adds 4 coefficients (a, b, c, d). Use first 2 columns as (x, y) coordinates."
        )


class TPSGridDialog(BaseAnalysisDialog):
    """TPS Deformation Grid configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("TPS Deformation Grid"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        grid_group = self.add_parameter_group(_("Grid Settings"))
        grid_layout = QVBoxLayout(grid_group)

        row_layout = QHBoxLayout()
        row_layout.addWidget(QLabel(_("Grid rows:")))
        self._grid_rows = QSpinBox()
        self._grid_rows.setRange(5, 30)
        self._grid_rows.setValue(15)
        row_layout.addWidget(self._grid_rows)
        grid_layout.addLayout(row_layout)

        col_layout = QHBoxLayout()
        col_layout.addWidget(QLabel(_("Grid columns:")))
        self._grid_cols = QSpinBox()
        self._grid_cols.setRange(5, 30)
        self._grid_cols.setValue(15)
        col_layout.addWidget(self._grid_cols)
        grid_layout.addLayout(col_layout)

        self._show_vectors = QCheckBox(_("Show displacement vectors"))
        self._show_vectors.setChecked(True)
        grid_layout.addWidget(self._show_vectors)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "grid_rows": self._grid_rows.value(),
            "grid_cols": self._grid_cols.value(),
            "show_vectors": self._show_vectors.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Visualize Thin-Plate Spline deformation grid. The grid shows how landmark configurations are warped from source to target. Arrows show displacement vectors if enabled."
        )


class SpatialRipleyKDialog(BaseAnalysisDialog):
    """Ripley's K spatial point pattern analysis dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Ripley's K Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        dist_group = self.add_parameter_group(_("Distance Settings"))
        dist_layout = QVBoxLayout(dist_group)

        rmax_layout = QHBoxLayout()
        rmax_layout.addWidget(QLabel(_("Max distance (r_max):")))
        self._rmax_spin = QDoubleSpinBox()
        self._rmax_spin.setRange(0.01, 1000.0)
        self._rmax_spin.setValue(0.5)
        self._rmax_spin.setDecimals(3)
        rmax_layout.addWidget(self._rmax_spin)
        dist_layout.addLayout(rmax_layout)

        npoints_layout = QHBoxLayout()
        npoints_layout.addWidget(QLabel(_("Number of distances:")))
        self._npoints_spin = QSpinBox()
        self._npoints_spin.setRange(10, 200)
        self._npoints_spin.setValue(50)
        npoints_layout.addWidget(self._npoints_spin)
        dist_layout.addLayout(npoints_layout)

        sim_group = self.add_parameter_group(_("Monte Carlo Settings"))
        sim_layout = QVBoxLayout(sim_group)

        nsim_layout = QHBoxLayout()
        nsim_layout.addWidget(QLabel(_("Simulations:")))
        self._nsim_spin = QSpinBox()
        self._nsim_spin.setRange(19, 999)
        self._nsim_spin.setValue(99)
        self._nsim_spin.setSingleStep(10)
        nsim_layout.addWidget(self._nsim_spin)
        sim_layout.addLayout(nsim_layout)

        self._show_points = QCheckBox(_("Show point locations"))
        self._show_points.setChecked(True)
        sim_layout.addWidget(self._show_points)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "r_max": self._rmax_spin.value(),
            "n_r_values": self._npoints_spin.value(),
            "n_simulations": self._nsim_spin.value(),
            "show_points": self._show_points.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Ripley's K function analyzes spatial point patterns. L(r) > 0 indicates clustering, L(r) < 0 indicates regularity/dispersion. The envelope is from 95% Monte Carlo simulations under complete spatial randomness."
        )


class BiostratigraphyDialog(BaseAnalysisDialog):
    """Biostratigraphy (UA/RASC) configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Biostratigraphy Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        method_group = self.add_parameter_group(_("Method"))
        method_layout = QVBoxLayout(method_group)
        self._method_combo = QComboBox()
        self._method_combo.addItems(["UA (Unitary Associations)", "RASC (Ranking and Scaling)"])
        self._method_combo.setCurrentText("UA (Unitary Associations)")
        method_layout.addWidget(QLabel(_("Analysis method:")))
        method_layout.addWidget(self._method_combo)

        opt_group = self.add_parameter_group(_("Options"))
        opt_layout = QVBoxLayout(opt_group)

        # The ``min_events`` flag used to live here as a spinner but the
        # underlying ``UAAnalyzer.analyze`` (stratigraphy/biostratigraphy.py)
        # never exposed it; showing the spinner implied a feature that
        # did not exist.  The endemic-filter knob
        # (``min_section_occurrence``) and the UAZ similarity knob are
        # the controls that actually reach the engine, and they live
        # in the "Advanced UA Options" group below.

        self._rasc_iterations = QSpinBox()
        self._rasc_iterations.setRange(10, 500)
        self._rasc_iterations.setValue(100)
        self._rasc_iterations.setPrefix(_("RASC iterations: "))
        opt_layout.addWidget(self._rasc_iterations)

        # ---------------------------------------------------------------
        # Advanced UA-only options
        # ---------------------------------------------------------------
        ua_adv_group = self.add_parameter_group(_("Advanced UA Options"))
        ua_adv_layout = QVBoxLayout(ua_adv_group)

        # Endemic-species filter
        self._min_section_occurrence_spin = QSpinBox()
        self._min_section_occurrence_spin.setRange(1, 50)
        self._min_section_occurrence_spin.setValue(2)
        self._min_section_occurrence_spin.setToolTip(
            _(
                "Minimum number of distinct sections in which a taxon must be "
                "present. Endemic (local) species occurring in fewer sections are "
                "filtered out before the overlap graph is built. (Industrial UA "
                "data-cleaning, classical UAgraph heuristic.)"
            )
        )
        self._min_section_occurrence_spin.setPrefix(_("Min section occurrence (endemic filter): "))
        ua_adv_layout.addWidget(self._min_section_occurrence_spin)

        # UAZ similarity threshold
        self._uaz_similarity_spin = QDoubleSpinBox()
        self._uaz_similarity_spin.setRange(0.0, 1.0)
        self._uaz_similarity_spin.setSingleStep(0.05)
        self._uaz_similarity_spin.setDecimals(2)
        self._uaz_similarity_spin.setValue(0.80)
        self._uaz_similarity_spin.setToolTip(
            _(
                "Sørensen-style similarity threshold in [0, 1] used to merge "
                "highly overlapping Unitary Associations into Unitary Association "
                "Zones (UAZ). 0.80 is the empirical Guex (1991) default."
            )
        )
        self._uaz_similarity_spin.setPrefix(_("UAZ similarity threshold: "))
        ua_adv_layout.addWidget(self._uaz_similarity_spin)

        # Enable advanced UA preprocessing
        self._enable_cyclic_check = QCheckBox(_("Detect cyclic FAD/LAD contradictions (recommended)"))
        self._enable_cyclic_check.setChecked(True)
        self._enable_cyclic_check.setToolTip(
            _(
                "Run cross-section FAD/LAD ordering checks and emit structured "
                "warnings whenever a pair of taxa shows mutually exclusive "
                "ordering across sections (geological contradiction detection)."
            )
        )
        ua_adv_layout.addWidget(self._enable_cyclic_check)

    def get_parameters(self) -> dict[str, Any]:
        method_text = self._method_combo.currentText()
        method = "ua" if "UA" in method_text else "rasc"
        self._parameters = {
            "method": method,
            "rasc_iterations": self._rasc_iterations.value(),
            "min_section_occurrence": self._min_section_occurrence_spin.value(),
            "uaz_similarity_threshold": self._uaz_similarity_spin.value(),
            "enable_cyclic_check": self._enable_cyclic_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "UA finds maximal cliques of overlapping events to identify biozones. "
            "RASC uses dynamic programming to find optimal event ranking. Both are "
            "methods for quantitative biostratigraphy.\n\n"
            "Advanced options:\n"
            " * Endemic-species filter: removes local taxa whose cross-section "
            "occurrence is below the threshold.\n"
            " * UAZ similarity threshold: merges highly similar UAs into Unitary "
            "Association Zones (Guex 1991).\n"
            " * Cyclic contradiction detection: flags FAD/LAD ordering inversions."
        )


class WaveletDialog(BaseAnalysisDialog):
    """Wavelet CWT configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Wavelet Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        wavelet_group = self.add_parameter_group(_("Wavelet Settings"))
        wavelet_layout = QVBoxLayout(wavelet_group)
        self._wavelet_combo = QComboBox()
        self._wavelet_combo.addItems(["morlet", "ricker", "mexican_hat"])
        self._wavelet_combo.setCurrentText("morlet")
        wavelet_layout.addWidget(QLabel(_("Wavelet type:")))
        wavelet_layout.addWidget(self._wavelet_combo)

        scale_group = self.add_parameter_group(_("Scale Settings"))
        scale_layout = QVBoxLayout(scale_group)

        min_layout = QHBoxLayout()
        min_layout.addWidget(QLabel(_("Min scale:")))
        self._min_scale = QSpinBox()
        self._min_scale.setRange(1, 199)
        self._min_scale.setValue(2)
        min_layout.addWidget(self._min_scale)
        scale_layout.addLayout(min_layout)

        max_layout = QHBoxLayout()
        max_layout.addWidget(QLabel(_("Max scale:")))
        self._max_scale = QSpinBox()
        # The two ranges used to be independent (min 1-50, max 10-200), so a
        # min >= max pair produced an empty scale vector and the analysis
        # crashed on an empty CWT grid.  The bounds are now linked so that
        # cannot be expressed in the UI any more.
        self._max_scale.setRange(2, 200)
        self._max_scale.setValue(50)
        self._max_scale.setMinimum(self._min_scale.value() + 1)
        max_layout.addWidget(self._max_scale)
        scale_layout.addLayout(max_layout)

        self._min_scale.valueChanged.connect(self._on_min_scale_changed)
        self._max_scale.valueChanged.connect(self._on_max_scale_changed)

    def _on_min_scale_changed(self, value: int) -> None:
        """Keep ``max_scale`` strictly above ``min_scale``."""
        if self._max_scale.minimum() != value + 1:
            self._max_scale.setMinimum(min(value + 1, self._max_scale.maximum()))

    def _on_max_scale_changed(self, value: int) -> None:
        """Keep ``min_scale`` strictly below ``max_scale``.

        The constraint is enforced on the VALUE, not on the spin's range.
        Clamping ``_min_scale.maximum()`` to ``value - 1`` ratcheted itself
        shut: raising ``min_scale`` pushes ``max_scale`` up one step (see
        :meth:`_on_min_scale_changed`), which then lowered min's maximum
        again, and Qt silently discards a ``setValue`` beyond the current
        maximum. With the initial max of 50 that pinned min at 50 and made
        every value in 51..199 of its DECLARED 1..199 range unreachable.
        Lowering the value keeps the whole declared range usable and still
        guarantees ``min < max``.
        """
        if self._min_scale.value() > value - 1:
            self._min_scale.setValue(max(value - 1, self._min_scale.minimum()))

    def _validate_parameters(self) -> bool:
        """Reject an inverted or degenerate scale range."""
        return self._min_scale.value() < self._max_scale.value()

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "wavelet": self._wavelet_combo.currentText(),
            "min_scale": self._min_scale.value(),
            "max_scale": self._max_scale.value(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Wavelet CWT provides time-frequency analysis for non-stationary signals. Morlet wavelet is good for oscillatory signals. Ricker (Mexican Hat) is better for sharp transitions."
        )


class CCADialog(BaseAnalysisDialog):
    """CCA/RDA configuration dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Canonical Correspondence Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        method_group = self.add_parameter_group(_("Method"))
        method_layout = QVBoxLayout(method_group)
        self._method_combo = QComboBox()
        self._method_combo.addItems(["CCA", "RDA"])
        self._method_combo.setCurrentText("CCA")
        method_layout.addWidget(QLabel(_("Ordination method:")))
        method_layout.addWidget(self._method_combo)

        comp_group = self.add_parameter_group(_("Components (CCA)"))
        comp_layout = QVBoxLayout(comp_group)
        self._n_comp_spin = QSpinBox()
        self._n_comp_spin.setRange(2, 10)
        self._n_comp_spin.setValue(3)
        self._n_comp_spin.setPrefix(_("Constrained axes: "))
        comp_layout.addWidget(self._n_comp_spin)

        # Permutation-based significance test. ``CCAAnalyzer.analyze``
        # accepts ``n_permutations`` (default 999, ``0`` skips the
        # test but still returns F / Wilks) and ``random_seed`` (passed
        # to a local ``np.random.default_rng`` for reproducibility).
        # The default 999 matches ``vegan::anova.cca``; setting it to
        # 0 is a legitimate "fit only, no permutation test" choice.
        perm_group = self.add_parameter_group(_("Significance Test (permutation)"))
        perm_layout = QFormLayout(perm_group)

        self._n_perm_spin = QSpinBox()
        self._n_perm_spin.setRange(0, 99999)
        self._n_perm_spin.setValue(999)
        self._n_perm_spin.setSingleStep(100)
        perm_layout.addRow(_("Permutations:"), self._n_perm_spin)

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 10**6)
        self._seed_spin.setValue(42)
        perm_layout.addRow(_("Random seed (0 = non-reproducible):"), self._seed_spin)

        env_group = self.add_parameter_group(_("Environmental Variables"))
        env_layout = QVBoxLayout(env_group)
        self._env_col_list = QListWidget()
        self._env_col_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self._env_col_list.setMinimumHeight(100)
        env_layout.addWidget(QLabel(_("Select environmental variables:")))
        env_layout.addWidget(self._env_col_list)

    def set_column_names(self, species_cols: list[str], env_cols: list[str]) -> None:
        """Set available column names for selection."""
        self._env_col_list.clear()
        for col in env_cols:
            self._env_col_list.addItem(col)
        # Select all by default
        for i in range(self._env_col_list.count()):
            self._env_col_list.item(i).setSelected(True)

    def get_selected_env_columns(self) -> list[str]:
        """Get list of selected environmental column names."""
        return [item.text() for item in self._env_col_list.selectedItems()]

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "method": self._method_combo.currentText().lower(),
            "n_components": self._n_comp_spin.value(),
            "env_columns": self.get_selected_env_columns(),
            "n_permutations": int(self._n_perm_spin.value()),
            "random_seed": int(self._seed_spin.value()),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "CCA relates species composition to environmental variables using chi-square distance. RDA uses Euclidean distance and is suitable for continuous data. Both are constrained ordination methods."
        )


class IsotopeAnalysisDialog(BaseAnalysisDialog):
    """
    Isotope Time Series Analysis Configuration Dialog.

    Provides tools for analyzing isotope (δ13C, δ18O, 87Sr/86Sr, εNd) time series
    including trend extraction, excursion detection, spectral analysis, and
    correlation analysis.

    Parameters:
        detect_excursions: Whether to detect isotope excursions
        excursion_threshold: Z-score threshold for excursion detection
        excursion_min_duration: Minimum points for excursion
        compute_correlations: Whether to compute isotope correlations
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Isotope Time Series Analysis"), parent)
        self._setup_parameters()

    def _setup_parameters(self) -> None:
        # Excursion detection group
        exc_group = self.add_parameter_group(_("Excursion Detection"))
        exc_layout = QVBoxLayout(exc_group)

        self._detect_excursions = QCheckBox(_("Detect isotope excursions"))
        self._detect_excursions.setChecked(True)
        exc_layout.addWidget(self._detect_excursions)

        threshold_layout = QHBoxLayout()
        threshold_layout.addWidget(QLabel(_("Threshold (σ):")))
        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(1.0, 5.0)
        self._threshold_spin.setValue(2.0)
        self._threshold_spin.setSingleStep(0.1)
        threshold_layout.addWidget(self._threshold_spin)
        exc_layout.addLayout(threshold_layout)

        duration_layout = QHBoxLayout()
        duration_layout.addWidget(QLabel(_("Min duration (points):")))
        self._duration_spin = QSpinBox()
        self._duration_spin.setRange(1, 10)
        self._duration_spin.setValue(2)
        duration_layout.addWidget(self._duration_spin)
        exc_layout.addLayout(duration_layout)

        # Correlation group
        corr_group = self.add_parameter_group(_("Correlation"))
        corr_layout = QVBoxLayout(corr_group)
        self._compute_correlations = QCheckBox(_("Compute isotope correlations"))
        self._compute_correlations.setChecked(True)
        corr_layout.addWidget(self._compute_correlations)

        # Data info
        info_group = self.add_parameter_group(_("Data Requirements"))
        info_layout = QVBoxLayout(info_group)
        info_label = QLabel(
            _(
                "Data should contain depth, age, and isotope columns (δ13C, δ18O, etc.)\n"
                "First column: depth, Second column: age, Subsequent columns: isotope values"
            )
        )
        info_label.setWordWrap(True)
        info_layout.addWidget(info_label)

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "detect_excursions": self._detect_excursions.isChecked(),
            "excursion_threshold": self._threshold_spin.value(),
            "excursion_min_duration": self._duration_spin.value(),
            "compute_correlations": self._compute_correlations.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _("""
<h2>Isotope Time Series Analysis</h2>
<p>Analyzes isotope data (δ13C, δ18O, etc.) for trends, excursions, and correlations.</p>
<h3>Excursion Detection</h3>
<p>Excursions are periods where isotope values significantly deviate from the background.
Threshold is the number of standard deviations (σ) from the mean.</p>
<h3>Correlation Analysis</h3>
<p>Computes Pearson correlation coefficients between isotope pairs.</p>
        """)


class StratigraphicCorrelationDialog(BaseAnalysisDialog):
    """
    Stratigraphic Correlation Configuration Dialog.

    Provides tools for correlating stratigraphic sections using
    Dynamic Time Warping (DTW) or Euclidean distance methods, and for
    rendering the publication-quality multi-section correlation
    diagram (warping-path plot).

    Parameters:
        method: Correlation method (DTW or Euclidean)
        max_pairs: Maximum number of best-matching section pairs to draw.
        cmap_name: Colormap used to encode similarity score.
        render_plot: Whether to actually generate the figure.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Stratigraphic Correlation"), parent)
        self._setup_parameters()

    def set_column_labels(self, labels: list[str]) -> None:
        """Populate the height-column selector from the loaded data."""
        if not labels:
            return
        self._height_combo.clear()
        for idx, label in enumerate(labels):
            self._height_combo.addItem(f"{idx}: {label}", idx)

    def _setup_parameters(self) -> None:
        # Method group
        method_group = self.add_parameter_group(_("Correlation Method"))
        method_layout = QVBoxLayout(method_group)

        self._method_group = QButtonGroup()
        dtw_radio = QRadioButton(_("Dynamic Time Warping (DTW)"))
        dtw_radio.setChecked(True)
        euclidean_radio = QRadioButton(_("Euclidean Distance"))
        self._method_group.addButton(dtw_radio, 0)
        self._method_group.addButton(euclidean_radio, 1)
        method_layout.addWidget(dtw_radio)
        method_layout.addWidget(euclidean_radio)

        # Plot rendering group
        plot_group = self.add_parameter_group(_("Visualization"))
        plot_layout = QVBoxLayout(plot_group)

        self._render_plot_check = QCheckBox(_("Render multi-section warping-path diagram"))
        self._render_plot_check.setChecked(True)
        self._render_plot_check.setToolTip(
            _(
                "When enabled, generates a publication-quality figure showing "
                "all section columns plus similarity-coded DTW warping paths "
                "across the best-matching section pairs."
            )
        )
        plot_layout.addWidget(self._render_plot_check)

        # max_pairs
        self._max_pairs_spin = QSpinBox()
        # Allow -1 (special "render all pairs" sentinel) as well as the
        # natural 1..20 range. ``setRange(-1, 20)`` keeps the spinner
        # functional while letting the user type ``-1`` explicitly.
        self._max_pairs_spin.setRange(-1, 20)
        self._max_pairs_spin.setValue(3)
        self._max_pairs_spin.setPrefix(_("Max pairs to render: "))
        self._max_pairs_spin.setToolTip(
            _(
                "Maximum number of section pairs (ranked by DTW similarity) "
                "to display in the warping-path correlation panel. Use -1 for "
                "all pairs."
            )
        )
        plot_layout.addWidget(self._max_pairs_spin)

        # cmap_name
        self._cmap_combo = QComboBox()
        for name in [
            "viridis",
            "plasma",
            "inferno",
            "magma",
            "cividis",
            "RdBu",
            "coolwarm",
            "Spectral",
        ]:
            self._cmap_combo.addItem(name)
        self._cmap_combo.setCurrentText("viridis")
        plot_layout.addWidget(QLabel(_("Similarity colormap:")))
        plot_layout.addWidget(self._cmap_combo)

        # Height column selector
        data_group = self.add_parameter_group(_("Height Column"))
        data_layout = QVBoxLayout(data_group)
        data_layout.addWidget(QLabel(_("Column used as stratigraphic height for each sample:")))
        self._height_combo = QComboBox()
        self._height_combo.addItem(_("(first numeric column)"), 0)
        data_layout.addWidget(self._height_combo)

        # Data info
        info_group = self.add_parameter_group(_("Data Requirements"))
        info_layout = QVBoxLayout(info_group)
        info_label = QLabel(
            _(
                "Multiple data layouts are supported:\n"
                "  • 4+ columns: classical (height, thickness) pairs - "
                "h1, t1, h2, t2, ...\n"
                "  • 2-3 columns: one selected height column + each "
                "remaining column becomes one section whose 'signal' "
                "drives the DTW comparison (e.g. isotopes, abundance).\n"
                "  • 1 column: rendered as a single self-correlated section."
            )
        )
        info_label.setWordWrap(True)
        info_layout.addWidget(info_label)

    def get_parameters(self) -> dict[str, Any]:
        method_map = {0: "dtw", 1: "euclidean"}

        self._parameters = {
            "correlation_method": method_map[self._method_group.checkedId()],
            "render_plot": self._render_plot_check.isChecked(),
            "max_pairs": self._max_pairs_spin.value(),
            "cmap_name": self._cmap_combo.currentText(),
            "height_column": int(self._height_combo.currentData() or 0),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _("""
<h2>Stratigraphic Correlation</h2>
<p>Correlates stratigraphic sections using pattern matching algorithms and
renders a publication-quality warping-path diagram.</p>
<h3>Correlation Methods</h3>
<ul>
<li><b>DTW:</b> Dynamic Time Warping - aligns sections by minimizing warping distance</li>
<li><b>Euclidean:</b> Simple distance-based correlation</li>
</ul>
<h3>Visualization</h3>
<p>The warping-path diagram shows each section's column plus similarity-coded
DTW paths. Line colour, alpha and width are all driven by the per-pair
similarity score, so high-confidence ties are vivid solid lines and
controversial ties appear as faint dashed lines.</p>
        """)


class PaleoEnvironmentDialog(BaseAnalysisDialog):
    """
    Paleo-Environmental Reconstruction Dialog (Correspondence Analysis).

    Configures the :class:`ecology.paleoenv.PaleoEnvironmentReconstructor` and
    exposes the height-column / taxa-column selection plus the polarity-
    auto-calibration switch.

    Parameters exposed:
        height_column: Column index of the stratigraphic height array.
        taxon_columns: List of column indices to use as taxa.
        calibrate_direction: If True, the first CA axis is sign-corrected
            to positively correlate with the height array (the geological
            convention).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_("Paleo-Environmental Reconstruction"), parent)
        self._setup_parameters()

    def set_column_labels(self, labels: list[str]) -> None:
        """Populate the column selectors from the loaded data.

        The taxa list defaults to *all columns except the currently
        selected height column*, so the user gets a working analysis
        out of the box without having to manually deselect the height.
        When the user later changes the height-column selection, the
        taxa list is re-synchronised via :meth:`_on_height_changed`.
        """
        if not labels:
            return
        # Block signals while we rebuild so we don't trigger
        # ``_on_height_changed`` mid-build.
        self._height_combo.blockSignals(True)
        try:
            self._height_combo.clear()
            for idx, label in enumerate(labels):
                self._height_combo.addItem(f"{idx}: {label}", idx)
        finally:
            self._height_combo.blockSignals(False)

        # Cache the labels so we can rebuild the taxa list cheaply when
        # the height-column selection changes.
        self._cached_labels: list[str] = list(labels)
        self._rebuild_taxa_list()

    def _rebuild_taxa_list(self) -> None:
        """Refresh the taxa list to exclude the current height column.

        Selected indices that survive the rebuild are restored so the
        user does not lose their selection when only the height column
        changes. If the user's prior selection has been fully cleared
        by the rebuild (e.g. they had only the height column selected),
        we fall back to "select everything except the height column"
        so the user still has a runnable analysis configuration.
        """
        if not hasattr(self, "_cached_labels"):
            return
        previously_selected = set(self.get_selected_taxon_indices())
        height_idx = self._current_height_column()
        candidate_indices = [idx for idx in range(len(self._cached_labels)) if idx != height_idx]
        # Filter the prior selection down to indices that still exist.
        surviving_selection = {idx for idx in previously_selected if idx in candidate_indices}
        # If nothing of the user's selection survived, fall back to
        # selecting all remaining columns so the dialog stays usable.
        if not surviving_selection:
            surviving_selection = set(candidate_indices)

        self._taxa_list.blockSignals(True)
        try:
            self._taxa_list.clear()
            for idx in candidate_indices:
                label = self._cached_labels[idx]
                self._taxa_list.addItem(f"{idx}: {label}")
                item = self._taxa_list.item(self._taxa_list.count() - 1)
                if idx in surviving_selection:
                    item.setSelected(True)
        finally:
            self._taxa_list.blockSignals(False)

    def _current_height_column(self) -> int:
        """Return the currently-selected height column index, with
        defensive fallback to 0 when ``currentData()`` is ``None``."""
        data = self._height_combo.currentData()
        try:
            return int(data) if data is not None else 0
        except (TypeError, ValueError):
            return 0

    def _on_height_changed(self, _idx: int) -> None:
        """Re-build the taxa list whenever the height column changes."""
        self._rebuild_taxa_list()

    def _setup_parameters(self) -> None:
        # Header info
        info_group = self.add_parameter_group(_("Data Layout"))
        info_layout = QVBoxLayout(info_group)
        info_label = QLabel(
            _(
                "Select the column containing the stratigraphic height and the "
                "columns to use as fossil taxa abundances. The analysis runs a "
                "pure-Python Correspondence Analysis (CA, Benzécri / Greenacre) "
                "with auto polarity calibration, replacing FactoMineR::CA()."
            )
        )
        info_label.setWordWrap(True)
        info_layout.addWidget(info_label)

        # Height column
        height_group = self.add_parameter_group(_("Stratigraphic Height"))
        height_layout = QVBoxLayout(height_group)
        self._height_combo = QComboBox()
        self._height_combo.addItem(_("(first numeric column)"), 0)
        # When the user picks a new height column, refresh the taxa list
        # so the height column doesn't show up there.
        self._height_combo.currentIndexChanged.connect(self._on_height_changed)
        height_layout.addWidget(QLabel(_("Column index / label:")))
        height_layout.addWidget(self._height_combo)

        # Taxa columns
        taxa_group = self.add_parameter_group(_("Taxa Columns (multi-select)"))
        taxa_layout = QVBoxLayout(taxa_group)
        self._taxa_list = QListWidget()
        self._taxa_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self._taxa_list.setMinimumHeight(160)
        taxa_layout.addWidget(QLabel(_("Columns to use as fossil taxa abundances:")))
        taxa_layout.addWidget(self._taxa_list)

        # CA settings
        ca_group = self.add_parameter_group(_("CA Options"))
        ca_layout = QVBoxLayout(ca_group)
        self._calibrate_check = QCheckBox(_("Auto-calibrate polarity (recommended)"))
        self._calibrate_check.setChecked(True)
        self._calibrate_check.setToolTip(
            _(
                "Compute the Pearson correlation between the raw first CA axis "
                "and the stratigraphic height array. If the correlation is "
                "negative, automatically multiply the axis by -1 to enforce a "
                "monotonic paleo-environmental trend."
            )
        )
        ca_layout.addWidget(self._calibrate_check)

        self._render_plot_check = QCheckBox(_("Render paleo-environmental axis plot (vs. height)"))
        self._render_plot_check.setChecked(True)
        ca_layout.addWidget(self._render_plot_check)

    def get_selected_taxon_indices(self) -> list[int]:
        """Return the indices (in the data matrix) of selected taxon columns.

        The original column index is recovered by parsing the leading
        ``"<i>: <label>"`` text format set in :meth:`set_column_labels`.
        Duplicate indices are removed while preserving the user's
        selection order.
        """
        result: list[int] = []
        seen: set[int] = set()
        for item in self._taxa_list.selectedItems():
            try:
                col_idx = int(item.text().split(":", 1)[0].strip())
            except (ValueError, AttributeError):
                continue
            if col_idx in seen:
                continue
            seen.add(col_idx)
            result.append(col_idx)
        return result

    def get_parameters(self) -> dict[str, Any]:
        self._parameters = {
            "height_column": self._current_height_column(),
            "taxon_columns": self.get_selected_taxon_indices(),
            "calibrate_direction": self._calibrate_check.isChecked(),
            "render_plot": self._render_plot_check.isChecked(),
        }
        return self._parameters

    def _get_help_text(self) -> str:
        return _(
            "Correspondence Analysis (CA) is a multivariate ordination method "
            "designed for contingency-style abundance data. The reconstructed "
            "first axis serves as a quantitative paleo-environmental proxy "
            "(e.g. paleobathymetry in marine micropalaeontology). This module "
            "is a pure-Python replacement for R's FactoMineR::CA() with "
            "automatic Pearson-based polarity calibration."
        )
