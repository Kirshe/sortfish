"""Local accounts and revocable JWT sessions for the workspace API."""

import os
import secrets
import sqlite3
import time
import uuid

import jwt
from email_validator import EmailNotValidError, validate_email
from pwdlib import PasswordHash

SESSION_SECONDS = 12 * 60 * 60
ISSUER = "sortfish-workspace"
AUDIENCE = "sortfish-studio"


class Accounts:
    def __init__(self, workspace):
        self.workspace = workspace
        self.passwords = PasswordHash.recommended()
        self.dummy_hash = self.passwords.hash(secrets.token_urlsafe(32))
        configured = os.environ.get("EASY_CLASSIFIERS_JWT_SECRET", "")
        if configured and len(configured) < 32:
            raise ValueError("EASY_CLASSIFIERS_JWT_SECRET must contain at least 32 characters")
        with workspace.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL, created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_attempts (
                    bucket TEXT NOT NULL, window INTEGER NOT NULL, count INTEGER NOT NULL,
                    PRIMARY KEY (bucket, window)
                );
            """)
            # Persist a generated key so sessions survive application restarts.
            db.execute("INSERT OR IGNORE INTO workspace_settings VALUES ('jwt_secret', ?)",
                       (secrets.token_urlsafe(48),))
            self.signing_key = configured or db.execute(
                "SELECT value FROM workspace_settings WHERE name='jwt_secret'").fetchone()["value"]

    @staticmethod
    def credentials(data, signup=False):
        email, password = data.get("email"), data.get("password")
        if not isinstance(email, str) or len(email) > 254:
            raise ValueError("Provide a valid email address")
        try:
            email = validate_email(email.strip(), check_deliverability=False).normalized.casefold()
        except EmailNotValidError as exc:
            raise ValueError("Provide a valid email address") from exc
        if not isinstance(password, str) or not 1 <= len(password) <= 128:
            raise ValueError("Provide a password of at most 128 characters")
        if signup and len(password) < 12:
            raise ValueError("Use a password with 12 to 128 characters")
        return email, password

    def signup(self, email, password):
        user = {"id": uuid.uuid4().hex, "email": email, "created_at": int(time.time())}
        password_hash = self.passwords.hash(password)
        try:
            with self.workspace.connect() as db:
                db.execute("INSERT INTO users VALUES (?,?,?,?)",
                           (user["id"], email, password_hash, user["created_at"]))
        except sqlite3.IntegrityError:
            return None
        return user

    def login(self, email, password):
        with self.workspace.connect() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        # Unknown accounts still perform the same expensive password check.
        valid = self.passwords.verify(password, row["password_hash"] if row else self.dummy_hash)
        if not row or not valid:
            return None
        return {key: row[key] for key in ("id", "email", "created_at")}

    def create_session(self, user_id):
        issued = int(time.time())
        expires = issued + SESSION_SECONDS
        session_id = secrets.token_urlsafe(32)
        token = jwt.encode({"sub": user_id, "jti": session_id, "iat": issued, "exp": expires,
                            "iss": ISSUER, "aud": AUDIENCE}, self.signing_key, algorithm="HS256")
        with self.workspace.connect() as db:
            db.execute("DELETE FROM user_sessions WHERE expires_at<=?", (issued,))
            db.execute("INSERT INTO user_sessions VALUES (?,?,?)",
                       (self.workspace.secret_hash(session_id), user_id, expires))
        return token

    def claims(self, token):
        try:
            claims = jwt.decode(token, self.signing_key, algorithms=["HS256"], issuer=ISSUER,
                                audience=AUDIENCE, options={"require": ["sub", "jti", "iat", "exp", "iss", "aud"]})
            if not isinstance(claims["jti"], str) or not isinstance(claims["sub"], str):
                return None
            return claims
        except jwt.InvalidTokenError:
            return None

    def user(self, token):
        claims = self.claims(token)
        if claims is None:
            return None
        with self.workspace.connect() as db:
            row = db.execute("""SELECT u.id,u.email,u.created_at FROM users u
                JOIN user_sessions s ON s.user_id=u.id
                WHERE s.token_hash=? AND s.user_id=? AND s.expires_at>?""",
                (self.workspace.secret_hash(claims["jti"]), claims["sub"], int(time.time()))).fetchone()
        return dict(row) if row else None

    def revoke(self, token):
        claims = self.claims(token)
        if claims:
            with self.workspace.connect() as db:
                db.execute("DELETE FROM user_sessions WHERE token_hash=?",
                           (self.workspace.secret_hash(claims["jti"]),))

    def allow_attempt(self, address):
        """Persist a bounded five-minute authentication budget per client IP."""
        window = int(time.time()) // 300
        bucket = self.workspace.secret_hash(address)
        with self.workspace.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM auth_attempts WHERE window<?", (window,))
            row = db.execute("SELECT count FROM auth_attempts WHERE bucket=? AND window=?",
                             (bucket, window)).fetchone()
            if row and row["count"] >= 30:
                return False
            db.execute("INSERT INTO auth_attempts VALUES (?,?,1) "
                       "ON CONFLICT(bucket,window) DO UPDATE SET count=count+1", (bucket, window))
        return True

    def set_owner(self, kind, resource_id, user_id):
        if user_id:
            with self.workspace.connect() as db:
                db.execute("INSERT INTO resource_owners VALUES (?,?,?)", (kind, resource_id, user_id))

    def owns(self, kind, resource_id, user_id):
        with self.workspace.connect() as db:
            return db.execute("SELECT 1 FROM resource_owners WHERE kind=? AND resource_id=? AND user_id=?",
                              (kind, resource_id, user_id)).fetchone() is not None
