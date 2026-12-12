class SectionEnhancementAgent:
    """Improves resume sections for action, impact, and consistency."""

    key = "section"
    label = "Section enhancement"
    instructions = (
        "Improve the requested resume section or overall wording. Add supported quantification "
        "prompts, strong action verbs, and impact statements while preserving consistency across "
        "all sections. Use placeholders such as [add metric] rather than invented metrics."
    )
