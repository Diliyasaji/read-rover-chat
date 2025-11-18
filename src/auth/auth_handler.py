# src/auth/auth_handler.py
from fastapi import HTTPException, Depends
from src.auth.auth_client import auth_client
from src.adapters.sql_client import SQLClient

sql_client = SQLClient()

async def get_current_user(decoded_token: dict = Depends(auth_client.get_decoded_token)):
    """
    FastAPI dependency that extracts user info from Firebase token.
    Returns: {"email": ..., "name": ..., "role": ...}
    """
    email = decoded_token.get("email")
    if not email:
        raise HTTPException(status_code=400, detail="Email not found in Firebase token")
    
    # Get user from database
    user = sql_client.get_user_by_email(email)
    if not user:
        raise HTTPException(status_code=404, detail=f"User {email} not found in system")
    
    return {
        "email": email,
        "name": decoded_token.get("name", ""),
        "role": user.get("RoleName", "User")
    }

async def require_admin(user: dict = Depends(get_current_user)):
    """Require admin role."""
    if user.get("role") != "Admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user

async def require_user_or_admin(user: dict = Depends(get_current_user)):
    """Require User or Admin role."""
    role = user.get("role", "")
    if role not in ["User", "Admin"]:
        raise HTTPException(status_code=403, detail="User or Admin access required")
    return user