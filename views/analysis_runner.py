# =============================================================================
# FILE: views/analysis_runner.py
# =============================================================================
"""
A dialog that runs any catalogued analysis from a generated form.

WHY GENERATED RATHER THAN WRITTEN
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Nineteen new analyses landed this release, and each bespoke dialog in
this codebase costs about a hundred lines: a class, four widget
set-ups, a ``get_parameters`` that has to stay in step with the
analyzer's signature, a plot call, and two i18n catalog entries in each
language. Nineteen of those is two thousand lines of mostly-mechanical
form-building that rots the moment a default changes.

The catalog already knows every analysis by module, class and method, so
``inspect.signature`` gives the parameters, and the annotations are
regular enough to render: across every entry in the catalog there are
integers, floats, booleans, strings, arrays, ``list[str]`` and
``list[int]``, and **no signature fails to resolve**. So the form is
built from the signature instead of written per analysis.

WHAT IT IS NOT
~~~~~~~~~~~~~~
It is not a replacement for the purpose-built dialogs that exist for
PCA, CCA, the morphometrics analyses and the rest. Those have
domain-specific controls -- a preview canvas, a shape sketch, a
tree viewer -- that a generated form cannot produce, and for those the
hand-written path stays. This is the door for everything that has no
door yet, which is what makes the new analyses reachable from the
mouse rather than only from the script console.

Some analyses take a ``PhyloTree`` or a ``dict``; those parameters
cannot be built from a text field, so they are reported as unsupported
here and named in the message, pointing at the console where a tree is
already in scope.

An analysis that needs something the form has no field for at all --
a second matrix, a precomputed result -- is refused before it runs, and
the refusal says which parameter is missing and where to run it
instead. Letting the call fail with a TypeError about a missing
argument is not an explanation.

WHERE THE DATA GOES
~~~~~~~~~~~~~~~~~~~
The sheet is the analysis's input, and the parameter it belongs
in is not always the first one: ``growth_model(model, times, values)``
takes a model name first, and ``orbital_forcing(period_kyr, ...)`` takes
no data at all. So the parameter is found from the signature -- the
first one the annotation says is an array, or the one named ``data`` --
and the sheet is handed to that one. It is not a form field, because
the form sending it as well is a "got multiple values for argument".

Author: PaleoAST Development Team
version: 1.1.0
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config.i18n import _
from plugins.base import AnalysisResult, data_slot_name
from plugins.catalog import BUILTIN_ANALYSES
from plugins.registry import get_plugin_registry
from utils.exceptions import PaleoASTError, ValidationError
from utils.script_session import _format_result

logger = logging.getLogger(__name__)

# Names that mean "no value is needed" and so are not rendered.
_SKIPPED_PARAMETERS = frozenset({"self", "data", "kwargs", "args"})

# Types a text field cannot produce. Reported rather than guessed at.
# Parameters with no annotation whose meaning is nonetheless clear from
# the name. Deliberately narrow: a guess here produces a widget that
# silently sends the wrong type, so only names that are unambiguously
# label lists are listed. Anything else unannotated stays "unsupported"
# and is reported as such, which is recoverable -- the console takes any
# value the form cannot.
_UNANNOTATED_LABEL_LISTS = frozenset({"groups", "group_labels", "labels"})

# Unannotated parameters that are data objects, not strings. Listed so
# the form says "unsupported" with a reason instead of offering a text
# field that could never satisfy the analyzer.
_UNANNOTATED_OBJECTS = frozenset({"section", "sections", "result", "tree", "working_tree"})

# Annotation fragments a text field cannot produce. Stored lowercase
# and matched against a lowercased annotation -- a callback renders as
# "Callable" and a tree as "PhyloTree", so a case-sensitive comparison
# let both through as unrenderable with no reason attached.
_UNSUPPORTED_HINTS = (
    "phylotree",
    "phylonode",
    "callable",
    "dict[",
)

# Bounds by name, for the integer parameters whose sensible range is not
# derivable from the annotation alone. Without these a spin box defaults
# to 0-99 and "n_permutations" would silently become 99.
# Required integer parameters have no signature default. Starting them at
# zero made several forms fail before the user changed anything. These are
# conservative valid values; the analyzer still validates against the data.
_REQUIRED_INT_DEFAULTS: dict[tuple[str, str], int] = {
    ("fixed_count_summary", "window"): 5,
    ("correlation_confidence_interval", "n"): 3,
    ("cosine_taper", "length"): 2,
    ("date_to_day_number", "year"): 2000,
    ("date_to_day_number", "month"): 1,
    ("date_to_day_number", "day"): 1,
    ("detrend_polynomial_pp", "order"): 0,
    ("find_n_peaks", "n"): 1,
    ("moving_median", "window"): 3,
    ("multitaper_taper_count", "n_samples"): 4,
    ("moving_average_smooth", "span"): 3,
}

_INT_BOUNDS: dict[str, tuple[int, int, int]] = {
    "n_permutations": (1, 100000, 99),
    "permutations": (1, 100000, 999),
    "n_simulations": (1, 100000, 999),
    "n_components": (2, 200, 2),
    "n_clusters": (1, 200, 2),
    "n_init": (1, 500, 10),
    "n_points": (3, 2000, 40),
    "n_tapers": (1, 30, 4),
    "n_bands": (1, 200, 20),
    "column": (0, 100000, 0),
    "k": (1, 2000, 8),
    "nlags": (2, 2000, 40),
    "n_lags": (2, 2000, 40),
    "max_lag": (1, 100000, 20),
    "n_per_group": (1, 100000, 2),
    "n_bins": (2, 2000, 20),
    "degree": (1, 20, 2),
    "random_state": (0, 2**31 - 1, 0),
    "n_workers": (1, 256, 1),
}

# Float parameters whose range is worth bounding.
_FLOAT_BOUNDS: dict[str, tuple[float, float, float]] = {
    "power": (0.1, 10.0, 2.0),
    "span": (0.01, 1.0, 0.3),
    "alpha": (1e-6, 0.5, 0.05),
    "confidence": (0.5, 0.9999, 0.95),
    "confidence_level": (0.5, 0.9999, 0.95),
    "fap_level": (1e-4, 0.5, 0.05),
    "eps": (1e-12, 1.0, 1e-6),
}

# String parameters whose legal values are a tuple in the target module.
# Keyed by parameter name; the tuple is found by scanning module globals
# for a constant whose name contains the token.
_CHOICE_TOKEN: dict[str, tuple[str, ...]] = {
    "metric": ("DISTANCE", "METRIC"),
    "method": ("LINKAGE", "METHOD", "MODE"),
    "correlation": ("CORRELATION",),
    "scheme": ("SCHEME",),
    "form": ("ICC_FORM", "FORM"),
    "algorithm": ("ALGORITHM",),
    "alternative": ("ALTERNATIVE",),
}


@dataclass
class ParameterSpec:
    """One rendered parameter.

    Attributes:
        name: The keyword the analyzer expects.
        kind: ``int``, ``float``, ``bool``, ``str``, ``choice``,
            ``list_str``, ``list_int``, ``array`` or ``unsupported``.
        default: The signature default, used to seed the widget.
        choices: Legal values for ``choice``.
        detail: For unsupported parameters, what could not be rendered.
        widget: The built widget.
        toggle: For a number whose analyzer default is None, the "use
            this value" checkbox. Unchecked means the analyzer decides.
        column: For the ``array`` kind, the 0-based column of the sheet
            the parameter takes.
    """

    name: str
    kind: str
    default: Any
    widget: QWidget | None = None
    choices: tuple[str, ...] = ()
    detail: str = ""
    toggle: QCheckBox | None = None
    column: int = 0
    #: For the ``float_pair`` kind, the two spin boxes.
    pair_widgets: tuple[Any, Any] | None = None
    #: For the ``band_list`` kind, the text box holding "centre:halfwidth, ...".
    band_widget: Any = None
    #: For the ``point_list`` kind, the text box holding "x,y; x,y; ...".
    point_widget: Any = None

    def value(self) -> Any:
        """Read the widget, or None when the field is blank.

        A blank field means "leave the analyzer's own default alone",
        which is why every optional parameter is returned as ``None``
        rather than as a zero.

        A number whose analyzer default is None -- "how many
        components", where None means "as many as the data supports" --
        carries a toggle. Untouched, the toggle is off and the field
        reads as None, so the analyzer's own default survives. A spin
        box cannot be left empty, so without the toggle the form
        always sent a number and quietly changed what the analysis did.
        """
        if self.kind == "bool":
            return bool(self.widget.isChecked())  # type: ignore[union-attr]
        if self.kind in ("int", "float"):
            if self.toggle is not None and not self.toggle.isChecked():
                return None
            return self.widget.value()  # type: ignore[union-attr]
        if self.kind == "choice":
            index = self.widget.currentIndex()  # type: ignore[union-attr]
            return None if index <= 0 else self.widget.currentText()  # type: ignore[union-attr]
        if self.kind == "str":
            text = self.widget.text().strip()  # type: ignore[union-attr]
            return text or None
        if self.kind in ("list_str", "list_int"):
            text = self.widget.text().strip()  # type: ignore[union-attr]
            if not text:
                return None
            parts = [p.strip() for p in text.split(",") if p.strip()]
            return parts if self.kind == "list_str" else [int(p) for p in parts]
        if self.kind == "array":
            # The column number, not the data: the runner turns it into
            # the column itself.
            #
            # The number comes from the SPIN BOX, so the user can choose
            # the column.  It used to come from ``self.column``, which the
            # widget builder set to 0 for every array parameter -- so the
            # spin box was decorative, and every data slot of a
            # multi-slot analysis ended up on column 0.  The "coherence"
            # analysis, which wants a time axis and TWO records, was
            # handed the same column three times.
            if self.widget is None:
                return self.column
            column = int(self.widget.value())  # type: ignore[union-attr]
            if column < 0:
                # "-1" means "no column": an optional array parameter the
                # user left alone, which the analyzer's own default then
                # decides.
                return None
            return column
        if self.kind == "float_pair":
            if self.pair_widgets is None:
                return None
            low, high = self.pair_widgets
            pair = (float(low.value()), float(high.value()))
            if self.default is None and pair == (0.0, 0.0):
                # The analyzer's own default is None, and the boxes were
                # left alone -- so the analyzer decides, not the form.
                return None
            return pair
        if self.kind == "band_list":
            if self.band_widget is None:
                return None
            text = self.band_widget.text().strip()
            if not text:
                return None
            bands: list[tuple[float, float]] = []
            for chunk in text.split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if ":" not in chunk:
                    raise ValueError(f"{chunk!r} is not 'centre:half-width'")
                centre, half = chunk.split(":", 1)
                bands.append((float(centre), float(half)))
            if not bands:
                return None
            return tuple(bands)
        if self.kind == "point_list":
            if self.point_widget is None:
                return None
            text = self.point_widget.text().strip()
            if not text:
                if self.default is inspect.Parameter.empty:
                    raise ValueError(_("this field is required"))
                return None
            points: list[tuple[float, float]] = []
            for chunk in text.split(";"):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if "," not in chunk:
                    raise ValidationError(_("each point must be written as x,y"))
                x_text, y_text = chunk.split(",", 1)
                try:
                    points.append((float(x_text), float(y_text)))
                except ValueError as exc:
                    raise ValidationError(
                        _("point coordinates must be numbers"),
                        details={"point": chunk},
                        original_exception=exc,
                    ) from exc
            if not points:
                return None
            return points
        return None


def _is_array(annotation: str) -> bool:
    # ``npt.ArrayLike`` is an array type too: a module that says it takes
    # one means it, and the form can fill it with a column.
    return "NDArray" in annotation or "ndarray" in annotation or "ArrayLike" in annotation


def _is_number(value: Any) -> bool:
    """True for a real number, and not for a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _widen_to_default(low: int, high: int, default: Any) -> tuple[int, int]:
    """A range that contains the analyzer's own default.

    A spin box clamps whatever it is given to its range, so a default
    outside the range was silently changed on the way to the analyzer.
    The plot menu's "not set" sentinel of -1 became 0, which turned
    "do not group" into "group by the first column"; a default of 0 for
    "permutations" became 1, which turned "no permutation test" into a
    real one; and a default of 0.0 for "alpha" became 1e-06.

    The range exists to stop a nonsense value, not to override the
    analyzer, so it gives way to the default.
    """
    if default is None:
        return low, high
    return min(low, default), max(high, default)


def _base_type(annotation: str) -> str:
    """The first alternative of a union, as text."""
    return annotation.split("|")[0].strip().replace("'", "").replace("typing.", "")


def _find_choices(module: Any, parameter: str) -> tuple[str, ...]:
    """Legal string values for a parameter, from a declared constant.

    Scans module-level tuples of strings for one whose name carries a
    token related to the parameter -- ``metric`` finds ``DISTANCE_METRICS``,
    ``method`` finds ``LINKAGE_METHODS``, ``correlation`` finds
    ``VALID_CORRELATIONS``. A token that matches nothing yields an empty
    tuple and the field degrades to free text rather than silently
    offering the wrong options.

    When the analyzer's own module has no such constant, the modules it
    has *imported* are searched next. That is the only safe fallback: a
    parameter named ``method`` or ``metric`` means something different in
    every domain, so reaching into an unrelated module for a constant with
    a matching name offered values the analyzer rejects. It also offered a
    value that silently selected a different analysis -- with
    stats/clustering.py's ``LINKAGE_METHODS`` in the drop-down, stats/cca.py
    took ``method='ward'`` and ran RDA instead of CCA, reporting
    ``method='rda'`` with no error at all.

    A vocabulary the analyzer genuinely shares lives in a module it imports,
    so it is still found. A vocabulary it does not share is not offered, and
    the field is free text instead.
    """
    tokens = _CHOICE_TOKEN.get(parameter, ())
    if not tokens:
        return ()

    def scan(target: Any) -> tuple[str, ...]:
        for name, value in vars(target).items():
            if not name.isupper():
                continue
            if not any(token in name for token in tokens):
                continue
            if isinstance(value, (tuple, list)) and value and all(isinstance(v, str) for v in value):
                return tuple(value)
        return ()

    found = scan(module)
    if found:
        return found

    import types

    for value in list(vars(module).values()):
        if not isinstance(value, types.ModuleType):
            continue
        try:
            fallback = scan(value)
        except Exception:  # pragma: no cover - a broken import cannot crash a form
            continue
        if fallback:
            return fallback
    return ()


def _annotation_text(annotation: Any) -> str:
    """Normalise a parameter annotation to text.

    Three shapes arrive here, and each loses information if handled
    naively:

    * A generic alias, ``list[int]``. Its ``__name__`` proxies back to
      the origin -- ``list[int].__name__`` is ``'list'`` -- so reading
      ``__name__`` first silently turns every ``list[int]`` into a bare
      ``list`` and the parameter stops being renderable. Hence
      ``repr`` for those, which keeps the subscript.
    * A plain type object, where ``str()`` gives ``"<class 'str'>"``.
      Quoting that before stripping yields ``"<class str>"``, which
      matches nothing -- which is how ``method`` and ``metric`` came out
      as free text instead of drop-downs in stats/clustering.py. So the
      class form is reduced to its ``__name__``.
    * A plain string, from ``from __future__ import annotations``.
    """
    import types

    if isinstance(annotation, str):
        return annotation.strip().replace("'", "").replace("typing.", "")
    if annotation is inspect.Parameter.empty:
        # The sentinel for "no annotation at all". Its __name__ is
        # "_empty", which matched none of the branches below and so left
        # every unannotated parameter both unrenderable AND unexplained.
        return ""
    if isinstance(annotation, types.GenericAlias):
        return repr(annotation).replace("typing.", "")
    name = getattr(annotation, "__name__", None)
    if isinstance(name, str):
        return name
    return str(annotation).replace("typing.", "")


def _build_specs(entry: Any, plugin: Any) -> list[ParameterSpec]:
    """Derive the parameter form for one catalogued analysis.

    The analyzer's module is imported here rather than at import time,
    so building the dialog for a category does not import all 78
    analyses' modules at once.
    """
    specs: list[ParameterSpec] = []
    try:
        target = plugin._resolve()
        signature = inspect.signature(getattr(target, entry.method))
    except Exception as exc:  # reported in the form rather than raised
        return [
            ParameterSpec(
                name=entry.name,
                kind="unsupported",
                default=None,
                detail=str(exc),
            )
        ]
    module = inspect.getmodule(getattr(type(target), "analyze", target))
    auto_slot = data_slot_name(signature)
    declared = getattr(entry, "data_slots", None)
    slots = tuple(declared) if declared is not None else ()
    for name, param in signature.parameters.items():
        if name in _SKIPPED_PARAMETERS:
            continue
        if name in slots:
            # This analysis wants a SERIES, so the sheet is cut into
            # columns and each slot takes one of them.  The form offers a
            # column selector for each, defaulting to the column the
            # slot's position implies -- the first slot is the time
            # axis, the second the measurement.
            #
            # The sheet used to go whole into the first slot, which made
            # a two-column sheet arrive as "the time axis was the whole
            # table and the values were never passed".
            spec = ParameterSpec(name=name, kind="array", default=param.default)
            spec.column = slots.index(name)
            specs.append(spec)
            continue
        if name == auto_slot:
            # The sheet goes here. The form must not also send it, or
            # the call fails with "got multiple values for argument".
            continue
        text = _annotation_text(param.annotation)
        lowered = text.lower()
        default = param.default
        base = text.split("|")[0].strip()
        spec = ParameterSpec(name=name, kind="unsupported", default=default)

        # Matched case-insensitively: the annotation for a callback
        # renders as "Callable", not "callable", and a case-sensitive
        # comparison let those through as unrenderable with no reason
        # attached.
        if any(hint in lowered for hint in _UNSUPPORTED_HINTS):
            spec.detail = base
            specs.append(spec)
            continue
        if base.startswith("tuple[float, float]"):
            # A pair of numbers: a range, a pair of periods.  The float
            # rule below would otherwise swallow it -- "float" is in
            # "tuple[float, float]" -- and render it as ONE number box,
            # which then failed to read "0.5, 2.0".
            spec.kind = "float_pair"
            specs.append(spec)
            continue
        if base.startswith("tuple[tuple[float, float]"):
            # A list of (centre, half-width) pairs: the orbital bands
            # the power decomposition runs over.
            spec.kind = "band_list"
            specs.append(spec)
            continue
        if "Sequence[Sequence[float]]" in text:
            # A list of (x, y) pairs: a control-point path, such as the
            # lower and upper edges of a filter's passband, which the
            # user draws as a curve and the form has to accept as text.
            # The generic array rule below would render this as a COLUMN
            # SELECTOR, which cannot express a path.
            spec.kind = "point_list"
            specs.append(spec)
            continue
        if _is_array(base) or "Sequence" in base:
            spec.kind = "array"
            specs.append(spec)
            continue
        if "list[str]" in text or base == "list[str]":
            spec.kind = "list_str"
            specs.append(spec)
            continue
        if "list[int]" in text or base == "list[int]":
            spec.kind = "list_int"
            specs.append(spec)
            continue
        # A bare list, or list[Any]. Across the whole catalog that shape
        # occurs twice, both on a "groups" parameter holding group labels
        # (anosim and permanova; paired_rank_test writes it as a bare
        # "list | None"). Verified by enumerating every annotation in the
        # catalog rather than assumed, so the mapping below cannot be
        # wrong for some other list-typed parameter today.
        if base in ("list", "list[Any]"):
            spec.kind = "list_str"
            specs.append(spec)
            continue
        if base == "bool":
            spec.kind = "bool"
            specs.append(spec)
            continue
        if base == "str":
            choices = _find_choices(module, name) if module else ()
            spec.kind = "choice" if choices else "str"
            spec.choices = choices
            specs.append(spec)
            continue
        # int and float are checked after bool and str so a union like
        # "int | None" resolves to the right branch, and float is checked
        # before int because "float" contains "int".
        if base == "float" or ("float" in text and "int" not in text.replace("float", "")):
            spec.kind = "float"
            specs.append(spec)
            continue
        if base == "int" or ("int" in text and "float" not in text):
            spec.kind = "int"
            specs.append(spec)
            continue
        # An unannotated parameter: fall back to the name, and only where
        # the name is unambiguous. An empty annotation text is not the same
        # as an unrecognised type, so it is checked separately.
        if text == "":
            if name in _UNANNOTATED_LABEL_LISTS:
                spec.kind = "list_str"
                specs.append(spec)
                continue
            if name in _UNANNOTATED_OBJECTS:
                spec.detail = "an object, not a value"
                specs.append(spec)
                continue
            spec.detail = "unannotated"
        else:
            # Anything that is not a renderable builtin still has to say
            # what it is. Falling through with an empty detail left the
            # user looking at "Unsupported here:" with nothing after it,
            # which is the same as no explanation at all. The type name
            # is the most useful thing available here and it costs
            # nothing to include.
            spec.detail = base or "unrecognised"
        specs.append(spec)
    return specs


build_specs = _build_specs


class AnalysisRunnerDialog(QDialog):
    """Pick a catalogued analysis, fill its parameters, run it.

    Parameters
    ----------
    parent:
        Parent widget.
    controller:
        The StatisticsController, used for its data.
    data_provider:
        Zero-argument callable returning the current data.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        controller: Any = None,
        data_provider: Any = None,
        on_figure: Any = None,
    ) -> None:
        """Build the dialog.

        ``on_figure(figure, name)`` is called instead of formatting the result
        when the run produces a matplotlib Figure -- the plot menu does, and
        text-formatting a Figure prints its object repr and loses the picture.
        """
        super().__init__(parent)
        self._logger = logging.getLogger(f"{__name__}.AnalysisRunnerDialog")
        self.setWindowTitle(_("Run Analysis"))
        self.resize(1000, 700)
        self._controller = controller
        self._data_provider = data_provider
        self._on_figure = on_figure
        self._registry = get_plugin_registry()
        self._entry: Any = None
        self._specs: list[ParameterSpec] = []
        self._build_ui()
        self._populate_list()

    # -- construction -----------------------------------------------------

    def _build_ui(self) -> None:
        """Lay out the picker, the parameter form and the output."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._list = QListWidget()
        self._list.currentItemChanged.connect(self._on_select)
        splitter.addWidget(self._list)

        right = QVBoxLayout()
        self._description = QLabel("")
        self._description.setWordWrap(True)
        right.addWidget(self._description)

        self._form_scroll = QScrollArea()
        self._form_scroll.setWidgetResizable(True)
        self._form_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._form_box = QGroupBox(_("Parameters"))
        self._form = QFormLayout(self._form_box)
        self._form_scroll.setWidget(self._form_box)
        right.addWidget(self._form_scroll, stretch=1)

        self._output = QPlainTextEdit()
        self._output.setReadOnly(True)
        right.addWidget(self._output, stretch=1)

        holder = QWidget()
        holder.setLayout(right)
        splitter.addWidget(holder)
        splitter.setSizes([260, 700])
        layout.addWidget(splitter, stretch=1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close_button = QPushButton(_("Close"))
        close_button.clicked.connect(self.reject)
        buttons.addWidget(close_button)
        run_button = QPushButton(_("Run"))
        run_button.setDefault(True)
        run_button.clicked.connect(self._on_run)
        buttons.addWidget(run_button)
        layout.addLayout(buttons)

    def _populate_list(self) -> None:
        """List every catalogued analysis, grouped by category."""
        from plugins.catalog import register_builtin_analyses

        register_builtin_analyses()
        self._list.clear()
        by_category: dict[str, list[Any]] = {}
        for entry in BUILTIN_ANALYSES:
            by_category.setdefault(entry.category, []).append(entry)
        for category in sorted(by_category):
            header = QListWidgetItem(f"{category}  ({len(by_category[category])})")
            header.setFlags(header.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self._list.addItem(header)
            for entry in sorted(by_category[category], key=lambda e: e.name):
                item = QListWidgetItem(f"    {entry.name}")
                item.setData(Qt.ItemDataRole.UserRole, entry.name)
                self._list.addItem(item)
        self._list.setCurrentRow(1 if self._list.count() > 1 else 0)

    # -- selection --------------------------------------------------------

    def _on_select(self, current: QListWidgetItem | None, _previous: Any) -> None:
        """Rebuild the parameter form for the newly selected analysis."""
        previous_widgets = [child for child in self._form_box.children() if isinstance(child, QWidget)]
        while self._form.count():
            self._form.takeAt(0)
        for widget in previous_widgets:
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        self._specs = []
        if current is None:
            return
        name = current.data(Qt.ItemDataRole.UserRole)
        if not name:
            return
        entry = next((e for e in BUILTIN_ANALYSES if e.name == name), None)
        if entry is None:
            return
        self._entry = entry
        self._description.setText(entry.description)
        plugin = self._registry.get(entry.name)
        self._specs = build_specs(entry, plugin)
        for spec in self._specs:
            widget = self._build_widget(spec)
            if spec.kind == "unsupported":
                self._form.addRow(
                    spec.name,
                    QLabel(_("Unsupported here: {0}. Use the script console.").format(spec.detail or "?")),
                )
            else:
                self._form.addRow(spec.name, widget)
        self._form_scroll.verticalScrollBar().setValue(0)

    def _build_widget(self, spec: ParameterSpec) -> QWidget:
        """One widget per parameter kind."""
        if spec.kind == "int":
            low, high, step = _INT_BOUNDS.get(spec.name, (0, 100000, 1))
            required = spec.default is inspect.Parameter.empty
            default = spec.default if _is_number(spec.default) else None
            if required and default is None:
                default = _REQUIRED_INT_DEFAULTS.get((self._entry.name, spec.name))
            if required and default is None and self._entry.name == "pad_series" and spec.name == "length":
                sheet = self._current_data()
                if sheet is not None:
                    default = max(int(np.asarray(sheet).shape[0]), 2)
            if required and default is None:
                default = max(low, 1)
            low, high = _widen_to_default(low, high, default)
            box = QSpinBox()
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(int(default) if default is not None else low)
            spec.widget = box
            if required:
                # A REQUIRED number is always sent: the analyzer has no
                # default for it, so leaving the field out would fail the
                # call.  The "use it" toggle is for the optional ones.
                return box
            return self._optional_number(spec, box, default)
        if spec.kind == "float":
            low, high, step = _FLOAT_BOUNDS.get(spec.name, (-1e12, 1e12, 0.1))
            required = spec.default is inspect.Parameter.empty
            default = spec.default if _is_number(spec.default) else None
            low, high = _widen_to_default(low, high, default)
            box = QDoubleSpinBox()
            # The spin box rounds to its number of decimals, so a default
            # smaller than that resolution arrived as ZERO: a tolerance of
            # 1e-8 became 0.0, and the analysis rejected it as not
            # positive.  The decimals now follow the default.
            decimals = 6
            if default is not None and 0.0 < abs(default) < 1.0:
                decimals = min(15, max(decimals, int(np.ceil(-np.log10(abs(default)))) + 2))
            box.setDecimals(decimals)
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(float(default) if default is not None else low)
            spec.widget = box
            if required:
                return box
            return self._optional_number(spec, box, default)
        if spec.kind == "bool":
            box = QCheckBox()
            box.setChecked(bool(spec.default) if spec.default is not None else True)
            spec.widget = box
            return box
        if spec.kind == "choice":
            box = QComboBox()
            box.addItem(_("(default)"))
            box.addItems(list(spec.choices))
            if isinstance(spec.default, str) and spec.default in spec.choices:
                box.setCurrentText(spec.default)
            spec.widget = box
            return box
        if spec.kind == "array":
            # An array parameter is a column of the sheet. The form picks
            # the column and the runner hands the column over. This used
            # to be a text field: it accepted typing and threw it away,
            # and the analysis then failed with a TypeError about a
            # missing argument. Eighteen of the catalogued analyses have
            # an array parameter, and none of them could be run.
            #
            # The spin box starts on the column the slot implies, and
            # that column is NOT reset here: resetting it to 0 put every
            # data slot of a multi-slot analysis on the first column, so
            # an analysis that wants two records was handed the same
            # record twice.  "-1" means "no column", which is how an
            # optional array parameter is left to the analyzer's default.
            box = QSpinBox()
            box.setRange(-1, 100000)
            box.setSingleStep(1)
            # An OPTIONAL array parameter starts on "no column", so the
            # analyzer's own default decides.  Handing it the first
            # column instead put the time axis where a background
            # spectrum was expected, and the analysis then failed on a
            # length mismatch -- or, worse, analysed the time axis.
            if spec.default is None:
                box.setValue(-1)
            else:
                box.setValue(spec.column)
            spec.widget = box
            holder = QWidget()
            layout = QHBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(box)
            layout.addWidget(QLabel(_("column of the sheet (0 = the first column, -1 = none)")))
            layout.addStretch(1)
            return holder
        if spec.kind == "float_pair":
            # Two numbers side by side: a range of rates, a pair of
            # periods.  One box for "tuple[float, float]" would read
            # "0.5, 2.0" as a single number and fail.
            low = QDoubleSpinBox()
            high = QDoubleSpinBox()
            for box in (low, high):
                box.setDecimals(6)
                box.setRange(-1e12, 1e12)
                box.setSingleStep(0.1)
            if isinstance(spec.default, (tuple, list)) and len(spec.default) == 2:
                low.setValue(float(spec.default[0]))
                high.setValue(float(spec.default[1]))
            spec.pair_widgets = (low, high)
            spec.widget = low
            holder = QWidget()
            layout = QHBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(low)
            layout.addWidget(QLabel(_("to")))
            layout.addWidget(high)
            layout.addStretch(1)
            return holder
        if spec.kind == "band_list":
            # A list of (centre, half-width) pairs, written as
            # "100:5, 41:3, 23:2".
            line = QLineEdit()
            if isinstance(spec.default, (tuple, list)):
                line.setPlaceholderText(", ".join(f"{centre:g}:{half:g}" for centre, half in spec.default))
            spec.band_widget = line
            spec.widget = line
            holder = QWidget()
            layout = QHBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(line)
            layout.addWidget(QLabel(_("centre:half-width for each band")))
            layout.addStretch(1)
            return holder
        if spec.kind == "point_list":
            # A control-point path, written as "x,y; x,y; ...".
            line = QLineEdit()
            if isinstance(spec.default, (tuple, list)):
                line.setPlaceholderText("; ".join(f"{x:g},{y:g}" for x, y in spec.default))
            spec.point_widget = line
            spec.widget = line
            holder = QWidget()
            layout = QHBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(line)
            layout.addWidget(QLabel(_("x,y for each point, separated by semicolons")))
            layout.addStretch(1)
            return holder
        line = QLineEdit()
        if isinstance(spec.default, str):
            line.setPlaceholderText(spec.default)
        spec.widget = line
        return line

    def _optional_number(self, spec: ParameterSpec, box: QWidget, default: Any) -> QWidget:
        """Put an "use it" toggle in front of a number whose default is None.

        A parameter whose analyzer default is None means "the analyzer
        decides" -- how many components, how many iterations -- and a
        spin box cannot be left empty. Without the toggle the form
        always sent a number and changed what the analysis did.
        """
        if default is not None:
            return box
        toggle = QCheckBox(_("use this value"))
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(toggle)
        layout.addWidget(box)
        spec.toggle = toggle
        return holder

    # -- running ----------------------------------------------------------

    def _current_data(self) -> Any:
        """The spreadsheet, or None."""
        if self._data_provider is None:
            return None
        try:
            data = self._data_provider()
        except Exception:
            logger.debug("data provider raised", exc_info=True)
            return None
        if data is not None and hasattr(data, "raw_data"):
            return data.raw_data
        return data

    def _missing_parameters(self, plugin: Any) -> list[str]:
        """Required parameters the form cannot supply.

        An analysis that needs something the form has no field for -- a
        second matrix, a tree, a precomputed result -- cannot be run
        from here. Saying so is better than letting the call fail with
        a TypeError about a missing argument.
        """
        if self._entry is None:
            return []
        try:
            target = plugin._resolve()
            signature = inspect.signature(getattr(target, self._entry.method))
        except Exception:
            return []
        declared = getattr(self._entry, "data_slots", None)
        slots = set(tuple(declared)) if declared is not None else set()
        auto_slot = data_slot_name(signature)
        supplied = {spec.name for spec in self._specs if spec.kind != "unsupported"}
        missing: list[str] = []
        for name, param in signature.parameters.items():
            if name in ("self", "kwargs", "args"):
                continue
            if name == auto_slot or name in slots or name in supplied:
                continue
            if param.default is inspect.Parameter.empty:
                missing.append(name)
        return missing

    def _column_of(self, sheet: Any, index: Any, name: str) -> Any:
        """One column of the sheet, for a parameter that wants an array.

        Returns None, after explaining itself, when there is no sheet or
        the column is out of range.
        """
        if sheet is None:
            self._output.setPlainText(_("There is no data to take a column from."))
            return None
        array = np.asarray(sheet)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if index < 0 or index >= array.shape[1]:
            self._output.setPlainText(
                _("{0} is column {1}, but the data has {2} columns.").format(name, index + 1, array.shape[1])
            )
            return None
        return array[:, index]

    def _on_run(self) -> None:
        """Collect the form, run the analysis, show its summary."""
        if self._entry is None:
            return
        plugin = self._registry.get(self._entry.name)
        if plugin is None:
            self._output.setPlainText(_("No analysis named {0}.").format(self._entry.name))
            return

        missing = self._missing_parameters(plugin)
        if missing:
            self._output.setPlainText(
                _("{0} needs {1}, which this form cannot supply. Run it from the script console.").format(
                    self._entry.name, ", ".join(missing)
                )
            )
            return

        sheet = self._current_data()
        kwargs: dict[str, Any] = {}
        slot_values: dict[str, Any] = {}
        declared = getattr(self._entry, "data_slots", None)
        slots = set(tuple(declared)) if declared is not None else set()
        for spec in self._specs:
            if spec.kind == "unsupported":
                continue
            try:
                value = spec.value()
            except (ValueError, TypeError, PaleoASTError) as exc:
                self._output.setPlainText(_("Could not read {0}: {1}").format(spec.name, exc))
                return
            if spec.kind == "array":
                if value is None:
                    if spec.default is inspect.Parameter.empty:
                        self._output.setPlainText(
                            _("Could not read {0}: {1}").format(spec.name, _("this field is required"))
                        )
                        return
                    # The user left an optional column unset: the analyzer's
                    # own default decides.
                    continue
                column = self._column_of(sheet, value, spec.name)
                if column is None:
                    return
                if spec.name in slots:
                    # A data slot: the column goes to the slot, not to
                    # the analyzer's keyword, because the plugin routes
                    # the sheet to the slot itself.
                    slot_values[spec.name] = column
                else:
                    kwargs[spec.name] = column
                continue
            if value is not None:
                kwargs[spec.name] = value

        self._output.setPlainText(_("Running {0} ...").format(self._entry.name))
        try:
            # A declared-slot analysis must receive the slot mapping even when
            # every optional slot is unset. Passing the raw sheet in that case
            # makes the plugin demand all declared columns again.
            data = slot_values if getattr(self._entry, "data_slots", None) is not None else sheet
            outcome = plugin.analyze(data, **kwargs)
        except PaleoASTError as exc:
            # The project's own errors say what went wrong, in the
            # project's voice. A Python traceback in the output pane was
            # the wrong register: it names file paths and frames the
            # user cannot act on.
            self._output.setPlainText(str(exc))
            return
        except Exception:
            import traceback

            self._output.setPlainText(traceback.format_exc())
            return
        # The plot menu returns a matplotlib Figure. Formatting that as text
        # would print an object repr and throw the picture away, so a figure
        # goes to the canvas instead.
        #
        # The plugin wraps whatever the analysis returned in an
        # AnalysisResult, so the Figure is at .data. Testing the wrapper
        # itself was always False, so the callback never fired and the
        # plot menu never drew anything -- the user got the object repr
        # in a text pane, which is what this branch exists to prevent.
        payload = outcome.data if isinstance(outcome, AnalysisResult) else outcome
        if isinstance(payload, Figure):
            self._output.setPlainText(_("Figure drawn."))
            if self._on_figure is not None:
                try:
                    self._on_figure(payload, self._entry.name)
                except Exception:
                    import traceback

                    self._output.setPlainText(traceback.format_exc())
                    return
            self._logger.info("analysis runner: %s drew a figure", self._entry.name)
            return
        self._output.setPlainText(_format_result(outcome))
        self._logger.info("analysis runner: %s completed", self._entry.name)
