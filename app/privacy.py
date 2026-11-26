import re

def anonymize(text: str) -> str:
    text = re.sub(r'\b[\w.+-]+@[\w-]+\.[\w.]+\b', '[EMAIL]', text)
    text = re.sub(r'\+?\d[\d\s\-()]{8,}\d', '[PHONE]', text)
    return text