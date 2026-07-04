"""
backend/app/database.py

SQLAlchemy setup — creates the database engine and session factory.
Every other file that needs to talk to the database imports get_db from here.

Why SQLAlchemy over raw SQL?
  - Type safety and IDE autocompletion on queries
  - Easy migrations later with Alembic
  - Prevents SQL injection by default
  - Lets you swap databases (SQLite for dev, Postgres for prod) with one config change
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://crisis:crisis@localhost:5432/crisis_triage"
)

# echo=False in production — set to True temporarily if you want to see raw SQL
engine = create_engine(DATABASE_URL, echo=False)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """
    FastAPI dependency — yields a database session and closes it after the request.
    Used with Depends(get_db) in route handlers.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()