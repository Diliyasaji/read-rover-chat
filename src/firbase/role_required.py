from typing import List
from fastapi import Depends, HTTPException, status
from src.firbase.auth_client import auth_client
from src.adapters.sql_client import SQLClient

sql = SQLClient()

def require_role(*allowed_roles: str):
    """
    Role-based authorization dependency for endpoints.
    
    Usage:
        @router.get("/admin-only", dependencies=[Depends(require_role("Admin", "SuperAdmin"))])
    """
    async def role_checker(email: str = Depends(auth_client.get_email)):
        user = sql.get_user_by_email(email)
        if not user:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found in database")
        
        if not sql.check_user_role(email, list(allowed_roles)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required roles: {', '.join(allowed_roles)}"
            )
        return user
    
    return role_checker
