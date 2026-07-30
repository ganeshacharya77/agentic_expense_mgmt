"""Configuration settings for the Expense Approval Agent."""

# Dollar threshold below which expenses are automatically approved without LLM review
AUTO_APPROVE_THRESHOLD: float = 100.0

# Gemini model used exclusively for risk evaluation on expenses >= $100
MODEL_NAME: str = "gemini-3.1-flash-lite"
