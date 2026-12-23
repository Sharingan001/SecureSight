"""Make someone an administrator. Run it on the server, from the backend folder:

    python -m app.make_admin you@example.com            creates the account if needed
    python -m app.make_admin you@example.com --reset    also gives a new password and turns 2FA off
"""

import argparse
import asyncio

from app.database import async_session
from app.db import crud
from app.db.models import User
from app.security import reset_credentials


async def make_admin(email: str, reset: bool = False) -> str | None:
    """Returns the temporary password, if one was made."""
    async with async_session() as db:
        user = await crud.get_user_by_email(db, email)
        password = None
        if user is None:
            user = User(email=email)
            db.add(user)
            reset = True
        if reset:
            password = reset_credentials(user)
        user.role, user.is_active = "admin", True
        await crud.add_audit_log(db, user_email="server console", method="ADMIN",
                                 endpoint=f"made admin{' with a new password' if reset else ''}: {email}"[:255])
        await db.commit()
        return password


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make someone an administrator")
    parser.add_argument("email")
    parser.add_argument("--reset", action="store_true", help="also give a new password and turn 2FA off")
    args = parser.parse_args()
    password = asyncio.run(make_admin(args.email, args.reset))
    print(f"{args.email} is now an administrator.")
    if password:
        print(f"Temporary password: {password}\nSign in and change it under your name at the top right.")
