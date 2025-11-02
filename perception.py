from pydantic import BaseModel
from typing import Optional, List
import os
from dotenv import load_dotenv
from google import genai
import re
import json

# Optional: import log from agent if shared, else define locally
try:
    from agent import log
except ImportError:
    import datetime

    def log(stage: str, msg: str):
        now = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] [{stage}] {msg}")


load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class PerceptionResult(BaseModel):
    user_input: str
    intent: Optional[str]
    entities: List[str] = []
    tool_hint: Optional[str] = None


def extract_perception(user_input: str) -> PerceptionResult:
    """Extracts intent, entities, and tool hints using LLM"""

    prompt = f"""
You are an AI that extracts structured facts from user input.

Input: "{user_input}"

Return the response as a Python dictionary with keys:
- intent: (brief phrase about what the user wants)
- entities: a list of strings representing keywords or values (e.g., ["INDIA", "ASCII"])
- tool_hint: (name of the MCP tool that might be useful, if any)

Output only the dictionary on a single line. Do NOT wrap it in ```json or other formatting. Ensure `entities` is a list of strings, not a dictionary.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash", contents=prompt
        )
        raw = response.text.strip()
        log("perception", f"LLM output: {raw}")

        # Strip Markdown backticks and code blocks if present
        clean = re.sub(
            r"^```(?:json|python)?|```$", "", raw.strip(), flags=re.MULTILINE
        ).strip()
        clean = clean.strip()

        # Try to extract dictionary from the string if it's embedded in text
        # Handle nested braces by finding the first { and matching closing }
        if "{" in clean:
            start_idx = clean.find("{")
            brace_count = 0
            end_idx = start_idx
            for i in range(start_idx, len(clean)):
                if clean[i] == "{":
                    brace_count += 1
                elif clean[i] == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            if brace_count == 0:
                clean = clean[start_idx:end_idx]

        try:
            # Use json.loads instead of eval to properly handle null, true, false
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            # Fallback: try eval if json fails, but replace null first
            try:
                clean_python = (
                    clean.replace("null", "None")
                    .replace("true", "True")
                    .replace("false", "False")
                )
                parsed = eval(clean_python)
            except Exception as e:
                log("perception", f"⚠️ Failed to parse cleaned output: {e}")
                raise

        # Ensure parsed is a dict
        if not isinstance(parsed, dict):
            log("perception", f"⚠️ Parsed output is not a dictionary: {type(parsed)}")
            raise ValueError("Output is not a dictionary")

        # Fix common issues and ensure required fields exist
        if isinstance(parsed.get("entities"), dict):
            parsed["entities"] = list(parsed["entities"].values())
        elif not isinstance(parsed.get("entities"), list):
            parsed["entities"] = []

        # Ensure all fields have defaults
        parsed.setdefault("intent", None)
        parsed.setdefault("tool_hint", None)
        parsed.setdefault("entities", [])

        return PerceptionResult(user_input=user_input, **parsed)

    except Exception as e:
        log("perception", f"⚠️ Extraction failed: {e}")
        return PerceptionResult(user_input=user_input)
