from ..database.mysql import SessionLocal
from ..database.models import GmailAccount, Email
from ..gmail.gmail_reader import get_service


def sync_emails(account_id: int):

    db = SessionLocal()

    account = (
        db.query(GmailAccount)
        .filter(
            GmailAccount.id ==
            account_id
        )
        .first()
    )

    if not account:
        raise ValueError("Account not found")

    service = get_service(
        account
    )

    result = (
        service.users()
        .messages()
        .list(
            userId="me",
            maxResults=100
        )
        .execute()
    )

    messages = result.get(
        "messages",
        []
    )

    inserted = 0
    for msg in messages:

        gmail_id = msg["id"]

        existing = (
            db.query(Email)
            .filter(
                Email.gmail_id ==
                gmail_id
            )
            .first()
        )

        if existing:
            continue

        detail = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=gmail_id
            )
            .execute()
        )

        headers = detail[
            "payload"
        ].get(
            "headers",
            []
        )

        subject = ""
        sender = ""

        for h in headers:

            if h["name"] == "Subject":
                subject = h["value"]

            if h["name"] == "From":
                sender = h["value"]

        email = Email(

            gmail_account_id=
            account.id,

            gmail_id=
            gmail_id,

            subject=
            subject,

            sender=
            sender,

            snippet=
            detail.get(
                "snippet",
                ""
            ),

            body=
            detail.get(
                "snippet",
                ""
            )
        )

        db.add(email)

        inserted += 1

    db.commit()

    db.close()

    return inserted