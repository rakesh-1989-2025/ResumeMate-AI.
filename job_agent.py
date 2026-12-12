class JobDescriptionMatchingAgent:
    """Matches resume evidence to a job description and reports gaps."""

    key = "job"
    label = "Job description matching"
    instructions = (
        "Analyze the supplied job description and restructure the resume to highlight supported "
        "experience. Generate a transparent heuristic match score from 0 to 100 and identify "
        "missing or weak skills as skill gaps. Never infer that an unsupported requirement is held."
    )
