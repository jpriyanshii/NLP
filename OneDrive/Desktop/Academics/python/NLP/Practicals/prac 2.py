import re

text = """
Contact us at support@example.com or admin_team@company.org. 
Join the conversation using #NLP and #PythonProgramming! 
The event is scheduled for 15-08-2023, but the backup date is 2023/09/01. 
Call me at 555-123-4567 or reach out to the office at 987.654.3210.
"""

email_pattern = r"([a-zA-Z0-9._%+-]+)@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
usernames = re.findall(email_pattern, text)

hashtag_pattern = r"#\w+"
hashtags = re.findall(hashtag_pattern, text)

date_pattern = r"\b\d{2,4}[-/]\d{2}[-/]\d{2,4}\b"
dates = re.findall(date_pattern, text)

phone_pattern = r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"
phones = re.findall(phone_pattern, text)

print("Extracted Usernames:", usernames)
print("Extracted Hashtags: ", hashtags)
print("Extracted Dates:    ", dates)
print("Extracted Phones:   ", phones)