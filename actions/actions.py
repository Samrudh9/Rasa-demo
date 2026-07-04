"""
Custom Actions for Kannada Academic Bot
Handles CGPA, attendance, exam eligibility, and full academic status lookups.
Uses IndicNLP for normalizing extracted entity values.
"""
from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet
import logging
import re

logger = logging.getLogger(__name__)

# Try to import IndicNLP for entity normalization
try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    _normalizer = IndicNormalizerFactory().get_normalizer("kn")
    INDICNLP_AVAILABLE = True
except ImportError:
    _normalizer = None
    INDICNLP_AVAILABLE = False

# ──────────────────────────────────────────────────────────
# Mock Academic Database
# In your final submission, replace this with CSV/SQLite/Excel lookups
# ──────────────────────────────────────────────────────────
STUDENT_DB = {
    "MIT2026": {"name": "ರಾಹುಲ್",   "cgpa": 8.75, "attendance": 82},
    "45678":   {"name": "ಪ್ರಿಯಾ",    "cgpa": 9.10, "attendance": 91},
    "12345":   {"name": "ಕಿರಣ್",    "cgpa": 7.50, "attendance": 68},
    "98765":   {"name": "ಅನನ್ಯಾ",   "cgpa": 8.20, "attendance": 76},
}

ELIGIBILITY_THRESHOLD = 75  # Minimum attendance % for exam eligibility


def _normalize_entity(value: str) -> str:
    """Normalize an extracted entity value using IndicNLP if available."""
    if not value:
        return value
    # Strip whitespace and common punctuation
    cleaned = re.sub(r'[^\w]', '', value.strip())
    if INDICNLP_AVAILABLE and _normalizer:
        try:
            cleaned = _normalizer.normalize(cleaned)
        except Exception:
            pass
    return cleaned.upper()  # Uppercase for DB lookup consistency


def _get_student_id(tracker: Tracker) -> str:
    """Extract student_id from slot, falling back to entity extraction from latest message."""
    student_id = tracker.get_slot("student_id")

    if not student_id:
        # Try to extract from the latest message entities
        for entity in tracker.latest_message.get("entities", []):
            if entity.get("entity") == "student_id":
                student_id = entity.get("value")
                break

    if not student_id:
        # Last resort: try to find an alphanumeric ID pattern in the text
        text = tracker.latest_message.get("text", "")
        match = re.search(r'[A-Za-z]{0,5}\d{3,6}', text)
        if match:
            student_id = match.group(0)

    return _normalize_entity(student_id) if student_id else None


def _lookup_student(student_id: str) -> dict:
    """Look up student in the mock database."""
    return STUDENT_DB.get(student_id)


class ActionCheckCGPA(Action):
    """Handles the check_cgpa intent — returns the student's CGPA."""

    def name(self) -> Text:
        return "action_check_cgpa"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        student_id = _get_student_id(tracker)

        if not student_id:
            dispatcher.utter_message(
                text="ನಿಮ್ಮ CGPA ಪರಿಶೀಲಿಸಲು ದಯವಿಟ್ಟು ನಿಮ್ಮ ವಿದ್ಯಾರ್ಥಿ ಐಡಿ ಒದಗಿಸಿ. "
                     "ಉದಾಹರಣೆ: MIT2026 ಅಥವಾ 45678"
            )
            return []

        student = _lookup_student(student_id)
        if not student:
            dispatcher.utter_message(
                text=f"ಕ್ಷಮಿಸಿ, ವಿದ್ಯಾರ್ಥಿ ಐಡಿ '{student_id}' ನಮ್ಮ ದಾಖಲೆಯಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ. "
                     f"ದಯವಿಟ್ಟು ಸರಿಯಾದ ಐಡಿ ನೀಡಿ."
            )
            return [SlotSet("student_id", None)]

        dispatcher.utter_message(
            text=f"📊 ವಿದ್ಯಾರ್ಥಿ {student['name']} ({student_id}):\n"
                 f"• ಪ್ರಸ್ತುತ CGPA: {student['cgpa']}"
        )
        return [SlotSet("student_id", student_id)]


class ActionCheckAttendance(Action):
    """Handles the check_attendance intent — returns the student's attendance."""

    def name(self) -> Text:
        return "action_check_attendance"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        student_id = _get_student_id(tracker)

        if not student_id:
            dispatcher.utter_message(
                text="ನಿಮ್ಮ ಹಾಜರಾತಿ ಪರಿಶೀಲಿಸಲು ದಯವಿಟ್ಟು ನಿಮ್ಮ ವಿದ್ಯಾರ್ಥಿ ಐಡಿ ಒದಗಿಸಿ. "
                     "ಉದಾಹರಣೆ: MIT2026 ಅಥವಾ 45678"
            )
            return []

        student = _lookup_student(student_id)
        if not student:
            dispatcher.utter_message(
                text=f"ಕ್ಷಮಿಸಿ, ವಿದ್ಯಾರ್ಥಿ ಐಡಿ '{student_id}' ನಮ್ಮ ದಾಖಲೆಯಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ."
            )
            return [SlotSet("student_id", None)]

        status = "✅ ಸಾಕಷ್ಟು" if student['attendance'] >= ELIGIBILITY_THRESHOLD else "⚠️ ಕಡಿಮೆ (ಶಾರ್ಟೇಜ್)"
        dispatcher.utter_message(
            text=f"📋 ವಿದ್ಯಾರ್ಥಿ {student['name']} ({student_id}):\n"
                 f"• ಒಟ್ಟು ಹಾಜರಾತಿ: {student['attendance']}%\n"
                 f"• ಸ್ಥಿತಿ: {status}"
        )
        return [SlotSet("student_id", student_id)]


class ActionCheckExamEligibility(Action):
    """Handles the ask_exam_eligibility intent."""

    def name(self) -> Text:
        return "action_check_exam_eligibility"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        student_id = _get_student_id(tracker)

        if not student_id:
            dispatcher.utter_message(
                text="ಪರೀಕ್ಷಾ ಅರ್ಹತೆ ಪರಿಶೀಲಿಸಲು ದಯವಿಟ್ಟು ನಿಮ್ಮ ವಿದ್ಯಾರ್ಥಿ ಐಡಿ ಒದಗಿಸಿ. "
                     "ಉದಾಹರಣೆ: MIT2026"
            )
            return []

        student = _lookup_student(student_id)
        if not student:
            dispatcher.utter_message(
                text=f"ಕ್ಷಮಿಸಿ, ವಿದ್ಯಾರ್ಥಿ ಐಡಿ '{student_id}' ನಮ್ಮ ದಾಖಲೆಯಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ."
            )
            return [SlotSet("student_id", None)]

        eligible = student['attendance'] >= ELIGIBILITY_THRESHOLD
        if eligible:
            dispatcher.utter_message(
                text=f"✅ ವಿದ್ಯಾರ್ಥಿ {student['name']} ({student_id}):\n"
                     f"• ಹಾಜರಾತಿ: {student['attendance']}% (≥ {ELIGIBILITY_THRESHOLD}%)\n"
                     f"• ಫಲಿತಾಂಶ: ನೀವು ಪರೀಕ್ಷೆಗೆ ಅರ್ಹತೆ ಹೊಂದಿದ್ದೀರಿ! 🎓"
            )
        else:
            shortage = ELIGIBILITY_THRESHOLD - student['attendance']
            dispatcher.utter_message(
                text=f"⚠️ ವಿದ್ಯಾರ್ಥಿ {student['name']} ({student_id}):\n"
                     f"• ಹಾಜರಾತಿ: {student['attendance']}% (< {ELIGIBILITY_THRESHOLD}%)\n"
                     f"• ಫಲಿತಾಂಶ: ನೀವು ಪರೀಕ್ಷೆಗೆ ಅರ್ಹತೆ ಹೊಂದಿಲ್ಲ. {shortage}% ಕೊರತೆ ಇದೆ."
            )
        return [SlotSet("student_id", student_id)]


class ActionCheckStudentStatus(Action):
    """Handles the check_academic_status intent — returns full academic profile."""

    def name(self) -> Text:
        return "action_check_student_status"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        student_id = _get_student_id(tracker)

        if not student_id:
            dispatcher.utter_message(
                text="ದಯವಿಟ್ಟು ನಿಮ್ಮ ಸರಿಯಾದ ವಿದ್ಯಾರ್ಥಿ ಐಡಿ ಅಥವಾ ರೋಲ್ ಸಂಖ್ಯೆಯನ್ನು ಒದಗಿಸಿ. "
                     "ಉದಾಹರಣೆ: MIT2026 ಅಥವಾ 45678"
            )
            return []

        student = _lookup_student(student_id)
        if not student:
            dispatcher.utter_message(
                text=f"ಕ್ಷಮಿಸಿ, ವಿದ್ಯಾರ್ಥಿ ಐಡಿ '{student_id}' ನಮ್ಮ ದಾಖಲೆಯಲ್ಲಿ ಕಂಡುಬಂದಿಲ್ಲ. "
                     f"ದಯವಿಟ್ಟು ಸರಿಯಾದ ಐಡಿ ನೀಡಿ."
            )
            return [SlotSet("student_id", None)]

        eligible = student['attendance'] >= ELIGIBILITY_THRESHOLD
        eligibility = "ಅರ್ಹತೆ ಹೊಂದಿದ್ದೀರಿ ✅" if eligible else "ಅರ್ಹತೆ ಹೊಂದಿಲ್ಲ ⚠️ (ಶಾರ್ಟೇಜ್ ಇದೆ)"

        response_text = (
            f"📋 ವಿದ್ಯಾರ್ಥಿ {student['name']} ({student_id}) ರ ಸಂಪೂರ್ಣ ಶೈಕ್ಷಣಿಕ ವಿವರಗಳು:\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• ಪ್ರಸ್ತುತ CGPA: {student['cgpa']}\n"
            f"• ಒಟ್ಟು ಹಾಜರಾತಿ: {student['attendance']}%\n"
            f"• ಪರೀಕ್ಷಾ ಅರ್ಹತೆ: {eligibility}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        dispatcher.utter_message(text=response_text)
        return [SlotSet("student_id", student_id)]