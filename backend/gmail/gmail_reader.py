import os

from dotenv import load_dotenv

from google.oauth2.credentials import (
    Credentials
)

from googleapiclient.discovery import (
    build
)

load_dotenv()

def get_service(account):

    creds = Credentials(

        token=
        account.access_token,

        refresh_token=
        account.refresh_token,

        token_uri=
        account.token_uri,

        client_id=
        os.getenv(
            "GOOGLE_CLIENT_ID"
        ),

        client_secret=
        os.getenv(
            "GOOGLE_CLIENT_SECRET"
        )
    )

    return build(
        "gmail",
        "v1",
        credentials=creds
    )