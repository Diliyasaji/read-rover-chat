# scripts/ask_books.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

def check_environment():
    """Check if required environment variables are set."""
    required_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT", 
        "AZURE_OPENAI_EMBED_DEPLOYMENT"
    ]
    
    missing = []
    for var in required_vars:
        if not os.getenv(var):
            missing.append(var)
    
    if missing:
        print("❌ Missing required environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\n💡 Please create a .env file with these variables.")
        print("   See .env.example for the required format.")
        return False
    return True

if __name__ == "__main__":
    if not check_environment():
        sys.exit(1)
        
    try:
        from rag.pipeline import ask
        
        q = input("Ask about the library/books:\n> ")
        print("\n🧠 Answer:\n")
        print(ask(q))
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Make sure your Azure OpenAI credentials are correct.")
