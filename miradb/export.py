"""Convert stored TemplateModel JSON into downloadable formats."""

import json
import math

from mira.metamodel import TemplateModel
from mira.metamodel.template_model import Time
from mira.modeling import Model
from mira.modeling.ode import OdeModel
from mira.modeling.sbml import template_model_to_sbml_string


def load_template_model(data: dict) -> TemplateModel:
    """Return a TemplateModel from its JSON with a default time variable."""
    tm = TemplateModel.from_json(data)
    tm.time = Time(name="t", units=None)
    return tm


def to_sbml(tm: TemplateModel) -> str:
    """Return the model as an SBML XML string."""
    # SBML does not allow empty/nan parameter values
    for param in tm.parameters.values():
        if param.value is None or (
            isinstance(param.value, float) and math.isnan(param.value)
        ):
            param.value = 0.0
        elif not isinstance(param.value, (int, float)):
            try:
                param.value = float(param.value)
            except (TypeError, ValueError):
                param.value = 0.0
    return template_model_to_sbml_string(tm)


def to_sympy(tm: TemplateModel) -> str:
    """Return the model's ODEs as the source of a SymPy Python file."""
    return OdeModel(Model(tm), initialized=False).get_sympy_code()


def _clean_value(value):
    """Return a parameter value as a finite float or None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def to_starsim(tm: TemplateModel) -> str:
    """Return the model as a Starsim JSON string, for starsim.import_from."""
    from mira.modeling.starsim import template_model_to_starsim_json

    js = template_model_to_starsim_json(tm)
    for disease in js["diseases"]:
        # NaN is not valid JSON
        disease["pars"] = {
            k: _clean_value(v) for k, v in disease["pars"].items()
        }
    return json.dumps(js, indent=2)


def to_pygom(tm: TemplateModel) -> str:
    """Return the source of a Python file that builds the PyGOM model."""
    # PyGOM is an optional dependency, so import it only when needed
    from mira.modeling.pygom import PyGOMModel

    pm = PyGOMModel(Model(tm))
    values = {k: _clean_value(v) for k, v in pm.parameters.items()}

    lines = [
        '"""PyGOM model exported from MIRA-DB, see',
        'https://ukhsa-collaboration.github.io/pygom."""',
        "",
        "from pygom import Event, SimulateOde, Transition",
        "",
        f"states = {pm.states!r}",
        f"parameters = {list(pm.parameters)!r}",
        "",
        "events = [",
    ]
    for event in pm.events:
        lines.append("    Event(")
        lines.append("        transition_list=[")
        for t in event.transition_list:
            # PyGOM raises AttributeError for an unset origin or destination
            args = {
                "origin": getattr(t, "origin", None),
                "destination": getattr(t, "destination", None),
                "transition_type": t.transition_type.name,
            }
            args = ", ".join(f"{k}={v!r}" for k, v in args.items() if v)
            lines.append(f"            Transition({args}),")
        lines.append("        ],")
        lines.append(f"        rate={event.rate!r},")
        lines.append("    ),")
    lines += [
        "]",
        "",
        "model = SimulateOde(state=states, param=parameters, event=events)",
    ]

    known = {k: v for k, v in values.items() if v is not None}
    if known:
        lines.append(f"model.parameters = {known!r}")
    missing = [k for k, v in values.items() if v is None]
    if missing:
        lines.append(f"# Parameters without values: {', '.join(missing)}")
    initials = getattr(pm.pygom_model, "_x0", None)
    if initials is not None:
        initials = [float(x) for x in initials]
        lines.append(f"model.initial_values = ({initials!r}, 0)")
    else:
        lines.append(
            "# Set initial values with model.initial_values = ([...], 0)"
        )
    return "\n".join(lines) + "\n"
