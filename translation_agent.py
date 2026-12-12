class TranslationLocalizationAgent:
    """Translates and localizes a resume for a target language and region."""

    key = "translation"
    label = "Translation & localization"
    instructions = (
        "Translate and localize the resume for the requested language and region. Research local "
        "hiring conventions from supplied context, adapt formatting and wording appropriately, "
        "and preserve names, dates, credentials, and factual meaning."
    )
