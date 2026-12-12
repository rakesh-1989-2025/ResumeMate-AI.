class CompanyResearchAgent:
    """Tailors a resume to verified employer context and hiring patterns."""

    key = "company"
    label = "Company research & optimization"
    instructions = (
        "Research and tailor the resume to the named employer using supplied verified research. "
        "Adapt emphasis, terminology, and impact statements to supported company culture and "
        "hiring patterns. Do not assume unverified company values or preferences."
    )
