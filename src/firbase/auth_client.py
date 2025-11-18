# src/auth/auth_client.py
import os, json, firebase_admin
from firebase_admin import credentials, auth as firebase_auth
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBearer

class AuthClient:
    """
    Firebase Authentication wrapper for FastAPI.
    Validates Firebase token and extracts email.
    """

    def __init__(self):
        self._init_firebase()
        self.bearer = HTTPBearer()

    def _init_firebase(self):
        """Initialize Firebase with proper JSON decoding from environment."""
        try:
            secret_json = os.getenv("FIREBASE_SECRETS")
            if not secret_json:
                # Fallback to project ID only
                project_id = os.getenv("FIREBASE_PROJECT_ID")
                if project_id:
                    print(f"⚠️ Using Firebase with project ID only: {project_id}")
                    if not firebase_admin._apps:
                        firebase_admin.initialize_app(options={'projectId': project_id})
                    return
                raise Exception("Missing both FIREBASE_SECRETS and FIREBASE_PROJECT_ID env variables")

            # Clean up the JSON string from .env format
            secret_json = secret_json.strip()
            
            # Handle multiline JSON from .env file
            if secret_json.startswith('"') and secret_json.endswith('"'):
                secret_json = secret_json[1:-1]  # Remove outer quotes
            
            # Replace escaped newlines with actual newlines
            secret_json = secret_json.replace("\\n", "\n")
            
            # Parse the JSON
            try:
                firebase_config = json.loads(secret_json)
            except json.JSONDecodeError as e:
                print(f"❌ Firebase JSON decode error: {e}")
                print(f"First 100 chars of secret_json: {secret_json[:100]}...")
                raise Exception(f"Invalid FIREBASE_SECRETS JSON format: {e}")
            
            # Initialize Firebase with the credentials
            cred = credentials.Certificate(firebase_config)
            if not firebase_admin._apps:
                firebase_admin.initialize_app(cred)
            
            print(f"✅ Firebase initialized successfully with project: {firebase_config.get('project_id')}")
            
        except Exception as e:
            print(f"⚠️ Firebase initialization failed: {e}")
            # Fallback to project ID only
            project_id = os.getenv("FIREBASE_PROJECT_ID")
            if project_id:
                print(f"🔄 Falling back to project ID: {project_id}")
                if not firebase_admin._apps:
                    firebase_admin.initialize_app(options={'projectId': project_id})
            else:
                raise Exception(f"Firebase initialization completely failed: {e}")

    def verify_token(self, token: str):
        try:
            return firebase_auth.verify_id_token(token)
        except Exception:
            raise HTTPException(status_code=401, detail="Invalid Firebase token")

    def get_decoded_token(self, creds=Depends(HTTPBearer())):
        return self.verify_token(creds.credentials)

    def get_email(self, decoded=Depends(get_decoded_token)):
        email = decoded.get("email")
        if not email:
            raise HTTPException(status_code=400, detail="Email not found in Firebase token")
        return email


auth_client = AuthClient()
