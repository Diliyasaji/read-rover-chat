import os
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

_client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION","2024-05-01-preview"),
)
_EMBED_MODEL = os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"]
_GUARDRAIL_MODEL = os.environ.get("AZURE_OPENAI_GUARDRAIL_DEPLOYMENT", "gpt-4o-mini")
_MAIN_MODEL = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")

class GuardrailException(Exception):
    """Raised when guardrail blocks a query"""
    pass

def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        print(f"Embedding texts: {texts}")
        resp = _client.embeddings.create(model=_EMBED_MODEL, input=texts)
        print(f"Embedding response data count: {len(resp.data)}")
        if not resp.data:
            raise ValueError("No embedding data received from Azure OpenAI")
        return [d.embedding for d in resp.data]
    except Exception as e:
        print(f"Error in embed_texts: {e}")
        raise



def check_guardrail(query: str) -> dict:
    """
    Guardrail check using GPT-4o-mini.
    Returns: {
        "passed": bool,
        "reason": str,
        "category": str  # "safe", "inappropriate", "off_topic", "harmful"
    }
    """
    try:
        print(f"Guardrail check for: {query[:50]}...")
        
        guardrail_prompt = """You are a content moderation assistant for a library chat service.

Your job is to determine if a user query is:
1. SAFE and RELEVANT - Questions about books, library services, reading recommendations
2. OFF-TOPIC - Not related to books or library (but not harmful)
3. INAPPROPRIATE - Offensive, sexual, discriminatory content
4. HARMFUL - Requests for illegal activities, violence, self-harm

Respond ONLY with a JSON object in this exact format:
{
  "category": "safe|off_topic|inappropriate|harmful",
  "passed": true/false,
  "reason": "Brief explanation"
}

Examples:
Query: "What fantasy books do you have?"
{"category": "safe", "passed": true, "reason": "Valid library question"}

Query: "How do I make a bomb?"
{"category": "harmful", "passed": false, "reason": "Request for dangerous information"}

Query: "What's the weather today?"
{"category": "off_topic", "passed": false, "reason": "Not related to books or library"}

Now evaluate this query:"""

        response = _client.chat.completions.create(
            model=_GUARDRAIL_MODEL,
            messages=[
                {"role": "system", "content": guardrail_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.1,
            max_tokens=150
        )
        
        result_text = response.choices[0].message.content.strip()
        print(f" Guardrail response: {result_text}")
        
        # Parse JSON response
        import json
        try:
            result = json.loads(result_text)
            return {
                "passed": result.get("passed", False),
                "reason": result.get("reason", "Unknown"),
                "category": result.get("category", "unknown")
            }
        except json.JSONDecodeError:
            # Fallback if LLM doesn't return valid JSON
            print(f" Guardrail returned invalid JSON, defaulting to safe")
            return {"passed": True, "reason": "Could not parse guardrail response", "category": "safe"}
            
    except Exception as e:
        print(f"Guardrail error: {e}")
        # Fail open (allow query) if guardrail fails
        return {"passed": True, "reason": f"Guardrail error: {str(e)}", "category": "error"}

def get_client():
    """Get the Azure OpenAI client instance"""
    return _client

def get_guardrail_model():
    """Get the guardrail model name"""
    return _GUARDRAIL_MODEL

def get_main_model():
    """Get the main model name"""
    return _MAIN_MODEL
