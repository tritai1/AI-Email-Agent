import base64
import email as email_lib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from email.utils import parseaddr, formataddr
import asyncio
from functools import partial
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from ..database.mysql import SessionLocal
from ..database.models import User, GmailAccount, Email
from ..services.sync_service import sync_emails
from ..gmail.oauth import create_flow
from ..gmail.gmail_reader import get_service
from ..rag.indexer import build_vector_db_for_account
from pydantic import BaseModel
from typing import Optional
from ..agents.nodes import SelectedEmailReplyInput, fast_reply_email, batch_classify_emails
from ..agents.email_agent_graph import email_agent_graph

router = APIRouter()
flow_store = {}


#  Health Check
@router.get("/")
def home():
    return {"message": "AI Email Agent Running"}


#  OAuth2 – Đăng nhập Gmail
@router.get("/auth/login")
def login():
    flow = create_flow()
    auth_url, state = flow.authorization_url(
        access_type="offline",
        prompt="consent",
        include_granted_scopes="true",
        code_challenge_method="S256",
    )
    flow_store[state] = flow
    return {"login_url": auth_url}


@router.get("/auth/callback")
def callback(code: str, state: str):
    flow = flow_store.get(state)
    if not flow:
        return HTMLResponse(content="""
        <html><body>
        <script>
            window.opener && window.opener.postMessage('gmail_auth_error', '*');
            window.close();
        </script>
        <p>Lỗi xác thực OAuth. Vui lòng thử lại.</p>
        </body></html>
        """)

    try:
        flow.fetch_token(code=code)
        creds = flow.credentials

        gmail_service = build("gmail", "v1", credentials=creds)
        profile = gmail_service.users().getProfile(userId="me").execute()
        gmail_address = profile["emailAddress"]

        db = SessionLocal()

        # Tìm hoặc tạo User
        user = db.query(User).filter(User.email == gmail_address).first()
        if not user:
            user = User(email=gmail_address)
            db.add(user)
            db.commit()
            db.refresh(user)

        # Tìm hoặc tạo GmailAccount
        account = db.query(GmailAccount).filter(
            GmailAccount.gmail_address == gmail_address
        ).first()

        if not account:
            account = GmailAccount(
                user_id=user.id,
                gmail_address=gmail_address,
                access_token=creds.token,
                refresh_token=creds.refresh_token,
                token_uri=creds.token_uri,
                scopes=",".join(creds.scopes),
            )
            db.add(account)
        else:
            account.access_token = creds.token
            if creds.refresh_token:
                account.refresh_token = creds.refresh_token

        db.commit()
        db.close()

        # Trả về trang HTML: thông báo thành công → đóng popup
        return HTMLResponse(content=f"""
        <html>
        <head><title>Đăng nhập thành công</title></head>
        <body style="font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;background:#f8fafc;">
            <div style="text-align:center;background:white;padding:2rem 3rem;border-radius:16px;box-shadow:0 4px 24px rgba(0,0,0,0.08);">
                <div style="font-size:3rem">✅</div>
                <h2 style="color:#22c55e;margin:0.5rem 0">Kết nối thành công!</h2>
                <p style="color:#64748b;margin:0 0 1rem">{gmail_address}</p>
                <p style="color:#94a3b8;font-size:0.8rem">Cửa sổ này sẽ tự động đóng...</p>
            </div>
            <script>
                // Gửi thông báo về trang cha và đóng popup
                if (window.opener) {{
                    window.opener.postMessage({{
                        type: 'gmail_auth_success',
                        email: '{gmail_address}'
                    }}, '*');
                }}
                setTimeout(() => window.close(), 1500);
            </script>
        </body>
        </html>
        """)

    except Exception as e:
        return HTMLResponse(content=f"""
        <html><body>
        <script>
            window.opener && window.opener.postMessage('gmail_auth_error', '*');
            window.close();
        </script>
        <p>Lỗi: {str(e)}</p>
        </body></html>
        """)


#  Accounts – Danh sách tài khoản đã kết nối
@router.get("/accounts")
def get_accounts():
    """Trả về danh sách tất cả các tài khoản Gmail đã kết nối."""
    db = SessionLocal()
    accounts = db.query(GmailAccount).all()
    db.close()
    return [
        {
            "id": acc.id,
            "gmail_address": acc.gmail_address,
            "created_at": acc.created_at.isoformat() if acc.created_at else None,
        }
        for acc in accounts
    ]


#  Sync Emails – Đồng bộ, Phân loại & Rebuild Vector DB
@router.api_route("/sync-emails/{account_id}", methods=["GET", "POST"])
async def sync(account_id: int):
    try:
        loop = asyncio.get_event_loop()
        
        # 1. Đồng bộ email từ Gmail (chạy trong executor)
        count = await loop.run_in_executor(
            None, partial(sync_emails, account_id)
        )

        vector_db_rebuilt = False
        if count > 0:
            print(f"[Sync] Đã thêm {count} email mới. Đang rebuild Vector DB cho account {account_id}...")
            try:
                # 2. Rebuild Vector DB (chạy trong executor)
                await loop.run_in_executor(
                    None, partial(build_vector_db_for_account, account_id)
                )
                # Xóa cache FAISS cũ sau khi rebuild
                from ..rag.retriever import invalidate_cache
                invalidate_cache(account_id)
                print(f"[Sync] Rebuild Vector DB hoàn tất và đã xóa cache cũ.")
                vector_db_rebuilt = True
            except Exception as ve:
                print(f"[Sync] Cảnh báo: Không thể rebuild Vector DB: {ve}")

        # 3. Tự động phân loại hàng loạt các email chưa phân loại (chạy trong executor)
        print(f"[Sync] Bắt đầu phân loại tự động cho account {account_id}...")
        classification_result = await loop.run_in_executor(
            None, partial(batch_classify_emails, account_id, True)
        )
        classified_count = classification_result.get("classified", 0)

        return {
            "inserted": count, 
            "vector_db_rebuilt": vector_db_rebuilt,
            "classified": classified_count
        }

    except ValueError as e:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": str(e)},
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )



#  Emails – Lấy danh sách email (kèm category & priority từ DB)
@router.get("/emails/{account_id}")
def get_emails(account_id: int):
    db = SessionLocal()
    rows = (
        db.query(Email)
        .filter(Email.gmail_account_id == account_id)
        .order_by(Email.created_at.desc())
        .all()
    )

    result = []
    for row in rows:
        result.append(
            {
                "id": row.id,
                "gmail_account_id": row.gmail_account_id,
                "subject": row.subject,
                "sender": row.sender,
                "snippet": row.snippet,
                "category": row.category or "Unknown",
                "priority": row.priority or "Unknown",
            }
        )

    db.close()
    return result


#  Email Detail – Chi tiết một email cụ thể
@router.get("/email-detail/{account_id}/{email_id}")
def get_email_detail(account_id: int, email_id: int):
    """Trả về toàn bộ thông tin chi tiết của một email."""
    db = SessionLocal()
    email = (
        db.query(Email)
        .filter(Email.id == email_id, Email.gmail_account_id == account_id)
        .first()
    )
    db.close()
    if not email:
        raise HTTPException(status_code=404, detail="Email không tìm thấy.")
    return {
        "id": email.id,
        "gmail_id": email.gmail_id,
        "subject": email.subject or "(Không có tiêu đề)",
        "sender": email.sender or "(Không rõ người gửi)",
        "snippet": email.snippet or "",
        "body": email.body or email.snippet or "(Nội dung trống)",
        "category": email.category or "Unknown",
        "priority": email.priority or "Unknown",
        "created_at": email.created_at.isoformat() if email.created_at else None,
    }


#  Agent – RAG Search (tìm kiếm diện rộng)
class AgentQueryInput(BaseModel):
    query: str


@router.post("/rag/agent/{account_id}")
async def run_email_agent(account_id: int, payload: AgentQueryInput):
    try:
        initial_state = {
            "account_id": account_id,
            "user_query": payload.query,
            "evaluation_retry": 0,
            "guardrail_retry": 0,
            "retrieved_docs": [],
        }
        print(f"\nBắt đầu kích hoạt Agent Workflow cho tài khoản {account_id}...")
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None, partial(email_agent_graph.invoke, initial_state)
        )
        return {
            "status": "success",
            "data": {
                "plan": final_state.get("plan"),
                "category": final_state.get("category"),
                "priority": final_state.get("priority"),
                "total_docs_used": len(final_state.get("retrieved_docs", [])),
                "answer": final_state.get("final_response"),
            },
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )


#  Agent – Phản hồi email được chọn
@router.post("/agent/reply-selected/{account_id}")
async def reply_selected_email(account_id: int, payload: SelectedEmailReplyInput):
    """⚡ Fast Path: RAG retrieval + 1 LLM call (bỏ Planner + Graph)"""
    db = SessionLocal()
    try:
        email = (
            db.query(Email)
            .filter(Email.id == payload.email_id, Email.gmail_account_id == account_id)
            .first()
        )
        if not email:
            raise HTTPException(status_code=404, detail="Không tìm thấy email.")

        sender = email.sender or ""
        subject = email.subject or ""
        body = email.body or email.snippet or ""

    finally:
        db.close()

    print(f"\n[API] ⚡ FastPath Email ID {payload.email_id} (account {account_id})...")

    # Chạy fast_reply_email trong thread pool (không block event loop)
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        partial(
            fast_reply_email,
            account_id,
            payload.email_id,
            sender,
            subject,
            body,
            payload.user_feedback,
            payload.current_draft,
        )
    )

    return {
        "status": "success",
        "data": result,
    }


#  Send Reply – Gửi email phản hồi trực tiếp qua Gmail API
class SendReplyInput(BaseModel):
    email_id: int
    reply_body: str


@router.post("/send-reply/{account_id}")
def send_reply(account_id: int, payload: SendReplyInput):
    db = SessionLocal()
    try:
        # 1. Lấy email gốc và tài khoản Gmail
        email_record = (
            db.query(Email)
            .filter(
                Email.id == payload.email_id,
                Email.gmail_account_id == account_id,
            )
            .first()
        )
        if not email_record:
            raise HTTPException(status_code=404, detail="Không tìm thấy email gốc.")

        account = db.query(GmailAccount).filter(GmailAccount.id == account_id).first()
        if not account:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản Gmail.")

        # 2. Lấy Gmail service bằng refresh token của tài khoản
        service = get_service(account)

        # 3. Lấy thông tin threadId và Message-ID gốc để thiết lập reply chuẩn
        gmail_msg = (
            service.users()
            .messages()
            .get(userId="me", id=email_record.gmail_id, format="metadata",
                 metadataHeaders=["Message-ID", "Subject", "From", "To"])
            .execute()
        )

        thread_id = gmail_msg.get("threadId", "")
        headers_map = {
            h["name"].lower(): h["value"]
            for h in gmail_msg.get("payload", {}).get("headers", [])
        }
        original_message_id = headers_map.get("message-id", "")
        original_subject = headers_map.get("subject", email_record.subject or "")
        recipient = headers_map.get("from", email_record.sender or "")

        # 4. Xây dựng email MIME dạng sửa đổi
        mime_msg = MIMEMultipart()
        
        # Parse và encode tên người nhận một cách an toàn để tránh UnicodeEncodeError
        name, addr = parseaddr(recipient)
        if name:
            name = Header(name, 'utf-8').encode()
        mime_msg["To"] = formataddr((name, addr))
        
        mime_msg["From"] = f"me"
        
        # Encode subject chuẩn utf-8
        subj_str = (
            f"Re: {original_subject}"
            if not original_subject.lower().startswith("re:")
            else original_subject
        )
        mime_msg["Subject"] = Header(subj_str, "utf-8").encode()

        # Thiết lập header In-Reply-To và References để tạo thread đúng chuẩn
        if original_message_id:
            mime_msg["In-Reply-To"] = original_message_id
            mime_msg["References"] = original_message_id

        # Phần nội dung thư
        mime_msg.attach(MIMEText(payload.reply_body, "plain", "utf-8"))

        # 5. Mã hóa sang base64 URL-safe và gửi
        raw_bytes = mime_msg.as_bytes()
        raw_b64 = base64.urlsafe_b64encode(raw_bytes).decode("utf-8")

        send_body = {"raw": raw_b64}
        if thread_id:
            send_body["threadId"] = thread_id

        result = service.users().messages().send(userId="me", body=send_body).execute()

        return {
            "status": "success",
            "message": f"Đã gửi thư phản hồi thành công tới {recipient}.",
            "sent_message_id": result.get("id"),
            "thread_id": result.get("threadId"),
        }

    except HTTPException:
        raise
    except HttpError as e:
        import json
        import traceback
        traceback.print_exc()
        try:
            error_details = json.loads(e.content.decode("utf-8"))
            err_msg = error_details.get("error", {}).get("message", "")
            if "insufficient" in err_msg.lower() or "permission" in err_msg.lower():
                return JSONResponse(
                    status_code=403,
                    content={
                        "status": "error",
                        "message": "Tài khoản chưa cấp quyền gửi thư. Vui lòng nhấn 'Kết nối Gmail' trên giao diện để đăng nhập lại và tích chọn cấp quyền gửi thư (gmail.send)."
                    }
                )
        except Exception:
            pass
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Gmail API Error: {str(e)}"},
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )
    finally:
        db.close()
