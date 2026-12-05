from datetime import datetime, timezone
import os

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# 1. Local SQLite file today; PostgreSQL URL in Docker / Render
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./xray.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

# SQLite needs check_same_thread=False for FastAPI; Postgres uses {}
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

# 2. Connection manager ("engine") and per-request session maker
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Base(DeclarativeBase):
    pass

# 3. Our "predictions" table
class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    label = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    p_pneumonia = Column(Float, nullable=False)
    correct_label = Column(String, nullable=True)  # stays empty until /feedback
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

def create_tables():
    """Create database tables if they do not exist yet."""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Open a DB session for one request and always close it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

if __name__ == "__main__":
    create_tables()
    print("Database tables created!")