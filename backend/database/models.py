from sqlalchemy.orm import declarative_base
from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import String
from sqlalchemy import Text
from sqlalchemy import DateTime

from datetime import datetime

Base = declarative_base()


class User(Base):

    __tablename__ = "users"

    id = Column(
        Integer,
        primary_key=True
    )

    email = Column(
        String(255),
        unique=True,
        nullable=False
    )

    name = Column(
        String(255)
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class GmailAccount(Base):

    __tablename__ = "gmail_accounts"

    id = Column(
        Integer,
        primary_key=True
    )

    user_id = Column(
        Integer,
        nullable=False
    )

    gmail_address = Column(
        String(255),
        unique=True
    )

    access_token = Column(
        Text
    )

    refresh_token = Column(
        Text
    )

    token_uri = Column(
        Text
    )

    scopes = Column(
        Text
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )


class Email(Base):

    __tablename__ = "emails"

    id = Column(
        Integer,
        primary_key=True
    )

    gmail_account_id = Column(
        Integer,
        nullable=False
    )

    gmail_id = Column(
        String(255),
        unique=True
    )

    subject = Column(
        String(500)
    )

    sender = Column(
        String(500)
    )

    snippet = Column(
        Text
    )

    body = Column(
        Text
    )

    category = Column(
        String(100),
        default="Unknown"
    )

    priority = Column(
        String(100),
        default="Unknown"
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )