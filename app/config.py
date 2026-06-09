# app/config.py

import os
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    FTA Backend Configuration.

    All secrets and production URLs MUST come from environment variables.
    Only localhost fallbacks remain for local development convenience.
    """

    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # MongoDB (the shared platform database — same instance as every other service)
    MONGODB_URI: str = os.getenv(
        "MONGODB_URI",
        os.getenv("MONGOURL", "mongodb://localhost:27017"),
    )
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "fmea_db_preview")

    # Supabase (all from env — no hardcoded defaults)
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
    SUPABASE_JWT_SECRET: str = os.getenv("SUPABASE_JWT_SECRET", "")

    # AI
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    FTA_MODEL: str = os.getenv("FTA_MODEL", "claude-opus-4-8")

    # Server
    PORT: int = int(os.getenv("PORT", "5008"))
    HOST: str = os.getenv("HOST", "0.0.0.0")

    # Cross-backend URLs (from env — only localhost fallback)
    COLLABORATION_BACKEND_URL: str = os.getenv(
        "COLLABORATION_BACKEND_URL",
        "http://127.0.0.1:5002",
    )
    COLLABORATION_WEBHOOK_SECRET: str = os.getenv("COLLABORATION_WEBHOOK_SECRET", "")

    # CORS — driven by CORS_ORIGINS env var (comma-separated)
    @property
    def cors_origins(self) -> List[str]:
        origins = [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
        ]
        custom = os.getenv("CORS_ORIGINS", "")
        if custom:
            origins.extend([o.strip() for o in custom.split(",") if o.strip()])
        return origins

    CORS_ORIGINS: List[str] = []

    class Config:
        env_file = ".env"
        case_sensitive = True
        env_ignore_empty = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.CORS_ORIGINS = self.cors_origins
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print("  FTA Backend Configuration:")
        print(f"   Environment: {env}")
        print(f"   Database: {self.MONGODB_DATABASE}")
        print(f"   Port: {self.PORT}")
        print(f"   Model: {self.FTA_MODEL}")
        print(f"   Collaboration Backend: {self.COLLABORATION_BACKEND_URL}")
        self._warn_if_missing_required()

    def _warn_if_missing_required(self) -> None:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return
        required = {
            "SUPABASE_URL": self.SUPABASE_URL,
            "SUPABASE_ANON_KEY": self.SUPABASE_ANON_KEY,
            "SUPABASE_JWT_SECRET": self.SUPABASE_JWT_SECRET,
            "ANTHROPIC_API_KEY": self.ANTHROPIC_API_KEY,
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            print(f"⚠️  FTA Backend: missing required env vars in {env}: {missing}")


settings = Settings()
