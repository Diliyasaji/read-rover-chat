#!/usr/bin/env python3
"""
Deployment Validation Script for ReadRover Chat Service

Run this script to validate that your deployment environment is correctly configured.
"""

import os
import sys
import json
from typing import Dict, List

def check_required_env_vars() -> Dict[str, bool]:
    """Check if all required environment variables are set."""
    required_vars = {
        'AZURE_OPENAI_API_KEY': 'Azure OpenAI API key',
        'AZURE_OPENAI_ENDPOINT': 'Azure OpenAI endpoint URL',
        'AZURE_OPENAI_EMBED_DEPLOYMENT': 'Embedding model deployment name',
        'AZURE_OPENAI_CHAT_DEPLOYMENT': 'Chat model deployment name',
        'CHROMA_API_KEY': 'ChromaDB Cloud API key',
        'CHROMA_DATABASE': 'ChromaDB database name'
    }
    
    results = {}
    print("🔍 Checking Required Environment Variables:")
    
    for var, description in required_vars.items():
        value = os.getenv(var)
        if value:
            print(f"  ✅ {var}: Set")
            results[var] = True
        else:
            print(f"  ❌ {var}: Missing ({description})")
            results[var] = False
    
    return results

def validate_embedding_model() -> bool:
    """Validate that the correct embedding model is configured."""
    embed_model = os.getenv('AZURE_OPENAI_EMBED_DEPLOYMENT')
    expected_model = 'text-embedding-3-large'
    
    print(f"\n🎯 Checking Embedding Model Configuration:")
    
    if embed_model == expected_model:
        print(f"  ✅ Embedding model: {embed_model} (correct)")
        return True
    else:
        print(f"  ❌ Embedding model: {embed_model or 'Not set'}")
        print(f"     Expected: {expected_model}")
        print(f"     This will cause dimension mismatch errors!")
        return False

def test_azure_openai_connection() -> bool:
    """Test Azure OpenAI connection and embedding dimensions."""
    print(f"\n🔗 Testing Azure OpenAI Connection:")
    
    try:
        sys.path.append('src')
        from src.adapters.azure_openai import embed_texts
        
        # Test embedding
        test_embedding = embed_texts(["deployment test"])
        dimensions = len(test_embedding[0]) if test_embedding else 0
        
        if dimensions == 3072:
            print(f"  ✅ Embedding test successful: {dimensions} dimensions")
            return True
        else:
            print(f"  ❌ Embedding dimension mismatch: {dimensions} (expected 3072)")
            return False
            
    except Exception as e:
        print(f"  ❌ Azure OpenAI connection failed: {e}")
        return False

def test_chromadb_connection() -> bool:
    """Test ChromaDB connection and collection access."""
    print(f"\n💾 Testing ChromaDB Connection:")
    
    try:
        sys.path.append('src')
        from src.adapters.vector_client import health_check
        
        health = health_check()
        
        if health.get('status') == 'healthy':
            collections = health.get('collections', [])
            expected_collections = ['readrover-books', 'readrover-knowledge']
            
            print(f"  ✅ ChromaDB connection: {health.get('mode')} mode")
            print(f"  ✅ Available collections: {collections}")
            
            missing_collections = set(expected_collections) - set(collections)
            if missing_collections:
                print(f"  ⚠️  Missing collections: {list(missing_collections)}")
                return False
            
            return True
        else:
            print(f"  ❌ ChromaDB unhealthy: {health.get('error')}")
            return False
            
    except Exception as e:
        print(f"  ❌ ChromaDB connection failed: {e}")
        return False

def test_rag_pipeline() -> bool:
    """Test the complete RAG pipeline."""
    print(f"\n🤖 Testing RAG Pipeline:")
    
    try:
        sys.path.append('src')
        from src.rag.pipeline import ask_stream
        
        # Test with a simple query
        response_chunks = []
        for chunk in ask_stream("test query"):
            response_chunks.append(chunk)
            if len(''.join(response_chunks)) > 50:  # Get first 50 chars
                break
        
        response = ''.join(response_chunks)
        
        if len(response) > 10 and "error" not in response.lower():
            print(f"  ✅ RAG pipeline working: '{response[:50]}...'")
            return True
        else:
            print(f"  ❌ RAG pipeline issue: '{response}'")
            return False
            
    except Exception as e:
        print(f"  ❌ RAG pipeline failed: {e}")
        return False

def main():
    """Run all validation checks."""
    print("🚀 ReadRover Deployment Validation")
    print("=" * 50)
    
    # Run all checks
    checks = [
        ("Environment Variables", check_required_env_vars),
        ("Embedding Model", validate_embedding_model),
        ("Azure OpenAI Connection", test_azure_openai_connection),
        ("ChromaDB Connection", test_chromadb_connection),
        ("RAG Pipeline", test_rag_pipeline)
    ]
    
    results = {}
    for check_name, check_func in checks:
        try:
            if check_name == "Environment Variables":
                result = all(check_func().values())
            else:
                result = check_func()
            results[check_name] = result
        except Exception as e:
            print(f"  ❌ {check_name} check failed: {e}")
            results[check_name] = False
    
    # Summary
    print(f"\n📊 Validation Summary:")
    print("=" * 30)
    
    passed = sum(results.values())
    total = len(results)
    
    for check_name, passed_check in results.items():
        status = "✅ PASS" if passed_check else "❌ FAIL"
        print(f"  {check_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 All checks passed! Deployment should work correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} checks failed. Please fix issues before deploying.")
        print("\nSee DEPLOYMENT_CHECKLIST.md for detailed configuration instructions.")
        return 1

if __name__ == "__main__":
    sys.exit(main())