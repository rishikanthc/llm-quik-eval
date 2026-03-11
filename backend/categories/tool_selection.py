"""Tool selection eval category — tests the model's ability to choose the correct tool and arguments."""

import json

from categories.base import EvalCategory, EvalTask
from grammars import json_tool_call
from models import TaskScore
from scorers import score_tool_selection

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. Given the available tools "
    "and a user query, select the most appropriate tool and provide the correct "
    "arguments. Respond with valid JSON in the format "
    '{"tool": "<tool_name>", "arguments": {<key-value pairs>}}.'
)


class ToolSelectionCategory(EvalCategory):
    def __init__(self):
        self.name = "tool_selection"
        self.description = (
            "Tests the model's ability to select the correct tool from a set of "
            "available tools and provide appropriate arguments based on the user's "
            "query, with increasing complexity in tool sets and argument requirements."
        )

    def get_tasks(self) -> list[EvalTask]:
        return [
            # 1 — Simple: two tools, obvious choice
            EvalTask(
                name="web_search_weather",
                prompt=(
                    "Available tools:\n"
                    "- search_web(query: string) — Search the web for information\n"
                    "- calculator(expression: string) — Evaluate a math expression\n\n"
                    "User query: What's the weather like in Tokyo today?"
                ),
                expected_output=json.dumps({"tool": "search_web", "arguments": {"query": "weather in Tokyo today"}}),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "search_web",
                    "expected_args": {"query": "weather in Tokyo today"},
                },
            ),
            # 2 — Simple: email with multiple arguments
            EvalTask(
                name="send_email_meeting",
                prompt=(
                    "Available tools:\n"
                    "- send_email(to: string, subject: string, body: string) — Send an email\n"
                    "- read_email(id: string) — Read an email by its ID\n\n"
                    "User query: Email john@example.com about the meeting tomorrow at 3pm."
                ),
                expected_output=json.dumps({
                    "tool": "send_email",
                    "arguments": {"to": "john@example.com", "subject": "meeting", "body": "meeting tomorrow at 3pm"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "send_email",
                    "expected_args": {"to": "john@example.com", "subject": "meeting"},
                },
            ),
            # 3 — Calculator selection
            EvalTask(
                name="calculator_expression",
                prompt=(
                    "Available tools:\n"
                    "- search_web(query: string) — Search the web for information\n"
                    "- calculator(expression: string) — Evaluate a math expression\n"
                    "- set_reminder(time: string, message: string) — Set a reminder\n\n"
                    "User query: What is 15 percent of 240?"
                ),
                expected_output=json.dumps({"tool": "calculator", "arguments": {"expression": "240 * 0.15"}}),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "calculator",
                    "expected_args": {"expression": "240 * 0.15"},
                },
            ),
            # 4 — File operation among several tools
            EvalTask(
                name="create_file",
                prompt=(
                    "Available tools:\n"
                    "- read_file(path: string) — Read a file's contents\n"
                    "- write_file(path: string, content: string) — Write content to a file\n"
                    "- delete_file(path: string) — Delete a file\n"
                    "- list_directory(path: string) — List files in a directory\n\n"
                    "User query: Save the text 'Hello, World!' to a file called greeting.txt"
                ),
                expected_output=json.dumps({
                    "tool": "write_file",
                    "arguments": {"path": "greeting.txt", "content": "Hello, World!"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "write_file",
                    "expected_args": {"path": "greeting.txt", "content": "Hello, World!"},
                },
            ),
            # 5 — Database query tool
            EvalTask(
                name="database_query",
                prompt=(
                    "Available tools:\n"
                    "- query_database(sql: string, database: string) — Run a SQL query\n"
                    "- search_web(query: string) — Search the web\n"
                    "- send_notification(user_id: string, message: string) — Send a notification\n"
                    "- generate_report(report_type: string, date_range: string) — Generate a report\n\n"
                    "User query: Get all orders from the sales database where the amount exceeds 1000."
                ),
                expected_output=json.dumps({
                    "tool": "query_database",
                    "arguments": {"sql": "SELECT * FROM orders WHERE amount > 1000", "database": "sales"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "query_database",
                    "expected_args": {"database": "sales"},
                },
            ),
            # 6 — Calendar scheduling with date/time arguments
            EvalTask(
                name="schedule_meeting",
                prompt=(
                    "Available tools:\n"
                    "- create_event(title: string, date: string, time: string, duration: string) — Create a calendar event\n"
                    "- delete_event(event_id: string) — Delete a calendar event\n"
                    "- list_events(date: string) — List events for a given date\n"
                    "- send_email(to: string, subject: string, body: string) — Send an email\n"
                    "- set_reminder(time: string, message: string) — Set a reminder\n\n"
                    "User query: Schedule a team standup for March 15 at 9:00 AM, lasting 30 minutes."
                ),
                expected_output=json.dumps({
                    "tool": "create_event",
                    "arguments": {"title": "team standup", "date": "March 15", "time": "9:00 AM", "duration": "30 minutes"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "create_event",
                    "expected_args": {"title": "team standup", "date": "March 15", "time": "9:00 AM", "duration": "30 minutes"},
                },
            ),
            # 7 — Image processing tool selection
            EvalTask(
                name="resize_image",
                prompt=(
                    "Available tools:\n"
                    "- resize_image(path: string, width: string, height: string) — Resize an image\n"
                    "- crop_image(path: string, x: string, y: string, width: string, height: string) — Crop an image\n"
                    "- convert_format(path: string, output_format: string) — Convert image format\n"
                    "- apply_filter(path: string, filter_name: string) — Apply a filter to an image\n"
                    "- compress_image(path: string, quality: string) — Compress an image\n\n"
                    "User query: Resize the photo at /images/vacation.jpg to 800 by 600 pixels."
                ),
                expected_output=json.dumps({
                    "tool": "resize_image",
                    "arguments": {"path": "/images/vacation.jpg", "width": "800", "height": "600"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "resize_image",
                    "expected_args": {"path": "/images/vacation.jpg", "width": "800", "height": "600"},
                },
            ),
            # 8 — Deployment tool among DevOps tools
            EvalTask(
                name="deploy_service",
                prompt=(
                    "Available tools:\n"
                    "- deploy_service(service_name: string, environment: string, version: string) — Deploy a service\n"
                    "- rollback_service(service_name: string, environment: string) — Rollback to previous version\n"
                    "- check_health(service_name: string, environment: string) — Check service health\n"
                    "- view_logs(service_name: string, environment: string, lines: string) — View service logs\n"
                    "- scale_service(service_name: string, environment: string, replicas: string) — Scale service replicas\n"
                    "- restart_service(service_name: string, environment: string) — Restart a service\n\n"
                    "User query: Deploy version 2.4.1 of the auth-service to production."
                ),
                expected_output=json.dumps({
                    "tool": "deploy_service",
                    "arguments": {"service_name": "auth-service", "environment": "production", "version": "2.4.1"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "deploy_service",
                    "expected_args": {"service_name": "auth-service", "environment": "production", "version": "2.4.1"},
                },
            ),
            # 9 — Translation tool among language tools
            EvalTask(
                name="translate_text",
                prompt=(
                    "Available tools:\n"
                    "- translate(text: string, source_lang: string, target_lang: string) — Translate text\n"
                    "- summarize(text: string, max_length: string) — Summarize text\n"
                    "- analyze_sentiment(text: string) — Analyze sentiment of text\n"
                    "- extract_keywords(text: string, count: string) — Extract keywords from text\n"
                    "- check_grammar(text: string, language: string) — Check grammar\n"
                    "- detect_language(text: string) — Detect the language of text\n"
                    "- text_to_speech(text: string, language: string, voice: string) — Convert text to speech\n\n"
                    "User query: Translate 'Good morning, how are you?' from English to French."
                ),
                expected_output=json.dumps({
                    "tool": "translate",
                    "arguments": {"text": "Good morning, how are you?", "source_lang": "English", "target_lang": "French"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "translate",
                    "expected_args": {"text": "Good morning, how are you?", "source_lang": "English", "target_lang": "French"},
                },
            ),
            # 10 — Complex: many tools, nuanced query requiring correct argument mapping
            EvalTask(
                name="create_user_account",
                prompt=(
                    "Available tools:\n"
                    "- create_user(username: string, email: string, role: string) — Create a new user account\n"
                    "- delete_user(user_id: string) — Delete a user account\n"
                    "- update_user(user_id: string, field: string, value: string) — Update a user field\n"
                    "- list_users(role: string) — List users by role\n"
                    "- reset_password(user_id: string) — Reset a user's password\n"
                    "- assign_role(user_id: string, role: string) — Assign a role to a user\n"
                    "- send_email(to: string, subject: string, body: string) — Send an email\n"
                    "- generate_report(report_type: string, date_range: string) — Generate a report\n\n"
                    "User query: Create a new admin account for alice with the email alice@company.org."
                ),
                expected_output=json.dumps({
                    "tool": "create_user",
                    "arguments": {"username": "alice", "email": "alice@company.org", "role": "admin"},
                }),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "expected_tool": "create_user",
                    "expected_args": {"username": "alice", "email": "alice@company.org", "role": "admin"},
                },
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        return json_tool_call()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        return score_tool_selection(
            response,
            task.metadata["expected_tool"],
            task.metadata["expected_args"],
        )
