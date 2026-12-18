from __future__ import annotations


GEMINI_ACKNOWLEDGEMENT_TEXT = (
    "I understand and agree that document content and questions "
    "may be sent to Google's Gemini API."
)


class GeminiConsentRequired(RuntimeError):
    """Raised before any Gemini data-processing operation."""


def require_gemini_consent(acknowledged: bool) -> None:
    if acknowledged is not True:
        raise GeminiConsentRequired(
            "Gemini data-processing acknowledgement is required."
        )


def confirm_gemini_processing_cli(answer: str | None = None) -> bool:
    notice = (
        "Google Gemini processing notice:\n"
        "- Uploaded document text may be sent to Google's Gemini API for embeddings.\n"
        "- User questions and retrieved content may be sent for answer generation.\n"
        "Avoid uploading sensitive or confidential information.\n"
    )
    print(notice, end="")
    response = answer if answer is not None else input(
        "I understand and agree that document content and questions may be sent "
        "to Google's Gemini API? [y/N]: "
    )
    return response.strip().lower() in {"y", "yes"}
