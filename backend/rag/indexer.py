import sys
from pathlib import Path
import os
import pickle
base_dir = Path(__file__).resolve().parent
backend_dir = base_dir.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
import re
from database.mysql import SessionLocal
from database.models import Email, GmailAccount  
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

FAISS_INDEX_PATH = os.path.join("vector_db", "faiss_index")
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'[\u200b-\u200f\ufeff\u034f\u00ad]', '', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()
def build_vector_db_for_account(account_id: int):
    db = SessionLocal()
    # Chỉ lấy email thuộc về account_id này
    emails = db.query(Email).filter(Email.gmail_account_id == account_id).all()
    
    db.close()
    documents = []
    for email in emails:
        clean_subject = clean_text(email.subject)
        clean_sender = clean_text(email.sender)
        body_content = email.body or email.snippet or "" 
        clean_body = clean_text(body_content)
        content = f"Subject: {clean_subject}\nSender: {clean_sender}\n\nBody:\n{clean_body}"
        metadata = {
            "email_id": email.id,
            "gmail_id": email.gmail_id,
            "subject": email.subject,
            "sender": email.sender
        }
        documents.append(Document(page_content=content, metadata=metadata))

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    index_path = f"{FAISS_INDEX_PATH}_{account_id}"
    docs_pickle_path = f"{index_path}_docs.pkl"

    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)

    with open(docs_pickle_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"[Account {account_id}] Đã tạo xong bộ nhớ: {len(chunks)} chunks.")
    print("__________________________chunk__________________________________")
    print(chunks[:1])
    print("____________________________doc________________________________")
    print(documents[:1])
    return len(chunks)


def build_all_accounts_vector_db():
    print("==================================================")
    print("BẮT ĐẦU TIẾN TRÌNH QUÉT VÀ BUILD ALL VECTOR DBS")
    print("==================================================")
    
    db = SessionLocal()
    # Lấy danh sách tất cả các tài khoản đang có
    accounts = db.query(GmailAccount).all()
    db.close()

    if not accounts:
        print("Hệ thống hiện tại không có tài khoản Gmail nào.")
        return

    total_indexed_accounts = 0
    
    for account in accounts:
        print(f"\n➔ Đang xử lý tài khoản ID {account.id}: {account.gmail_address}")
        try:
            # Gọi hàm build cho riêng tài khoản này
            success = build_vector_db_for_account(account.id)
            if success:
                total_indexed_accounts += 1
        except Exception as e:
            print(f"Lỗi khi build dữ liệu cho account {account.id}: {e}")

    print("\n==================================================")
    print(f"HOÀN THÀNH! Đã cập nhật thành công {total_indexed_accounts}/{len(accounts)} tài khoản.")
    print("==================================================")