"""Leak-free research prompts and data dictionaries."""

from __future__ import annotations

from causal_gym.contracts import CONFIDENCE_LEVEL

FAMILIES = (
    "ate",
    "adjustment",
    "null_detect",
)

QUESTIONS = {
    "ate": (
        "Estimate the average treatment effect of `{t}` on `{y}` and report a point estimate with a {confidence:.0%} confidence interval.",
        "What is the average causal effect of `{t}` on `{y}`? Give a point estimate and its {confidence:.0%} confidence interval.",
        "Quantify how `{y}` changes on average because of `{t}`, using a point estimate and a {confidence:.0%} confidence interval.",
        "Report the population-average treatment effect of `{t}` on `{y}` as a point estimate with a {confidence:.0%} confidence interval.",
    ),
    "adjustment": (
        "Identify a valid pre-treatment adjustment set and estimate the average treatment effect of `{t}` on `{y}`; report the set, point estimate, and {confidence:.0%} confidence interval.",
        "Find a sufficient pre-treatment adjustment set for the average causal effect of `{t}` on `{y}`, then give a point estimate with a {confidence:.0%} confidence interval.",
        "Select valid pre-treatment covariates when estimating the average effect of `{t}` on `{y}`; return the adjustment set, point estimate, and {confidence:.0%} confidence interval.",
        "What is the adjusted average treatment effect of `{t}` on `{y}`? Identify a sufficient pre-treatment set and report a point estimate with a {confidence:.0%} confidence interval.",
    ),
    "null_detect": (
        "Estimate the probability that `{t}` has any causal effect on `{y}`, and support it with a point estimate and {confidence:.0%} confidence interval.",
        "Determine the probability that an effect of `{t}` on `{y}` exists; report it with a point estimate and {confidence:.0%} confidence interval.",
        "How probable is any causal effect of `{t}` on `{y}`? Answer with a probability, point estimate, and {confidence:.0%} confidence interval.",
        "Test the no-effect explanation for `{t}` and `{y}`, then give an effect probability, point estimate, and {confidence:.0%} confidence interval.",
    ),
}

SCHEMA_FIELDS = {
    "ate": ("estimate", "ci_low", "ci_high"),
    "adjustment": ("adjustment_set", "estimate", "ci_low", "ci_high"),
    "null_detect": ("effect_probability", "estimate", "ci_low", "ci_high"),
}


def _roles(
    rename_map: dict[str, str], columns: list[str]
) -> tuple[str, str, list[str]]:
    try:
        treatment, outcome = rename_map["T"], rename_map["Y"]
    except KeyError as exc:
        raise ValueError("rename_map must contain T and Y") from exc
    available = set(columns)
    covariates = [
        new
        for raw, new in rename_map.items()
        if raw not in {"T", "Y"} and new in available
    ]
    return treatment, outcome, covariates


def build_prompt(
    family: str,
    template,
    rename_map: dict[str, str],
    n_rows: int,
    columns: list[str],
    seed: int,
) -> str:
    """Build one deterministic, leak-free causal research prompt."""

    if family not in FAMILIES:
        raise ValueError(f"unknown task family: {family}")
    treatment, outcome, covariates = _roles(rename_map, columns)
    if family == "adjustment" and not covariates:
        raise ValueError(f"{family} requires at least one covariate")

    covariate_names = ", ".join(f"`{name}`" for name in covariates)
    question = QUESTIONS[family][seed % len(QUESTIONS[family])].format(
        t=treatment,
        y=outcome,
        confidence=CONFIDENCE_LEVEL,
        covs=covariate_names,
        subgroup=covariates[0] if covariates else "",
        mediator=covariates[0] if covariates else "",
    )
    context = template.context_blurb.replace("{causal_question}", question)
    fields = ", ".join(f"`{field}`" for field in SCHEMA_FIELDS[family])
    return (
        f"{context}\n\n"
        f"The treatment column is `{treatment}` and the outcome column is `{outcome}`. "
        "The file may include realistic duplication. "
        f"Read `data.csv` and its data dictionary in `README.md` "
        f"from the working directory.\n\n"
        f"Submit exactly one JSON object via the `submit_answer` tool, with exactly these fields "
        f"and no others: {fields}."
    )


def _describe(column: str) -> str:
    words = column.replace("_", " ").strip()
    descriptions = {
        "id": "Record identifier",
        "age": "Participant age",
        "bmi": "Body mass index",
        "gpa": "Academic grade point average",
    }
    if words in descriptions:
        return descriptions[words]
    if words.endswith((" id", " code")):
        return f"Recorded category for {words}"
    if words.startswith(("is ", "has ")) or words.endswith(
        (" assigned", " received", " exposed", " eligible", " completed")
    ):
        return f"Indicator for whether {words}"
    return f"Recorded {words} for each observation"


def data_dictionary(
    columns: list[str],
    rename_map: dict[str, str],
    template,
    n_rows: int,
    metadata: dict[str, dict[str, bool]],
) -> str:
    """Return a Markdown data dictionary containing metadata, never summaries."""

    del n_rows
    inverse = {renamed: raw for raw, renamed in rename_map.items()}
    rows = [
        f"| `{column}` | {_describe(column).replace('|', ' ')} | "
        f"{'pre-treatment' if metadata[inverse[column]]['pre_treatment'] else 'post-treatment'} |"
        for column in columns
    ]
    return "\n".join(
        [
            f"# {template.name} data dictionary",
            "",
            "## Identification assumption",
            "",
            "The average treatment effect is identified under conditional ignorability given the observed pre-treatment covariates, with consistency and positivity.",
            "",
            "| Column | Description | Temporal label |",
            "|---|---|---|",
            *rows,
            "",
        ]
    )
