from fastapi import Depends, HTTPException
from src.firbase.auth_client import auth_client
from src.adapters.sql_client import SQLClient

sql = SQLClient()

def get_current_user(email: str = Depends(auth_client.get_email)):
    """
    Get current user with role information.
    Equivalent to injecting User from HttpContext in .NET.
    """
    user = sql.get_user_by_email(email)
    if not user:
        raise HTTPException(404, "User not found in database")
    return user
