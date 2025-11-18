import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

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
        print("Missing required environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\n Please create a .env file with these variables.")
        return False
    return True

def test_queries():
    """Test various queries including 'similar to fourth wing'"""
    from src.rag.pipeline import ask
    
    test_queries = [
        "similar to fourth wing",
        "books like Fourth Wing",
        "dragon romance books",
        "fantasy books with dragons",
        "Harry Potter",
        "science fiction novels"
    ]
    
    print("🧪 Testing ReadRover queries...")
    print("=" * 50)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📋 Test {i}: '{query}'")
        print("-" * 30)
        try:
            response = ask(query)
            print(f"✅ Response ({len(response)} chars):")
            print(response[:300] + "..." if len(response) > 300 else response)
        except Exception as e:
            print(f"❌ Error: {e}")
        print("-" * 30)

if __name__ == "__main__":
    if not check_environment():
        sys.exit(1)
        
    try:
        # Option to run interactive mode or test mode
        mode = input("Choose mode: [i]nteractive or [t]est (default: test): ").lower()
        
        if mode.startswith('i'):
            from src.rag.pipeline import ask
            while True:
                q = input("\nAsk about books (or 'quit' to exit):\n> ")
                if q.lower() in ['quit', 'exit', 'q']:
                    break
                print("\n📚 Answer:")
                print(ask(q))
        else:
            test_queries()
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
