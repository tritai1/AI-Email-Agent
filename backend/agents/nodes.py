from typing import TypedDict, List, Dict, Any, Optional
from pathlib import Path
from langchain_core.documents import Document
import os
import json
from ..database.mysql import SessionLocal
from ..database.models import Email
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from ..rag.retriever import retrieve_email


dotenv_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=dotenv_path)

api_key = os.getenv("GOOGLE_API_KEY")


class BatchEmailItem(BaseModel):
    id: int = Field(description="ID email trong database")
    category: str = Field(description="Work | Personal | Finance | Spam | Support | Update")
    priority: str = Field(description="High | Medium | Low")

class BatchClassifyOutput(BaseModel):
    results: List[BatchEmailItem] = Field(description="Danh sách kết quả phân loại cho từng email")

class SelectedEmailReplyInput(BaseModel):
    email_id: int
    user_feedback: str = None  # dùng để nhập yêu cầu chỉnh sửa
    current_draft: str = None  # gửi lại để ai chỉnh sửa

class PlannerOutput(BaseModel):
    plan: str = Field(description="Mô tả ngắn gọn kế hoạch xử lý.")
    refined_query: str = Field(description="Câu lệnh tối ưu nhất để tìm kiếm dữ liệu RAG.")

class ClassifierOutput(BaseModel):
    category: str = Field(description="Danh mục email: Work, Personal, Finance, Spam, Support, Update.")
    priority: str = Field(description="Mức độ khẩn cấp: High, Medium, Low.")

class AgentStage(TypedDict):
    account_id: int
    email_id: int           # ID email trong DB để classifier có thể cập nhật
    user_query: str
    refined_query: str      # câu hỏi được planner tối ưu để search RAG
    plan: str               # kế hoạch của planner
    retrieved_docs: List[Document]
    category: str
    priority: str
    raw_draft: str
    final_response: str
    evaluation_retry: int
    guardrail_retry: int
    user_feedback: str
    current_draft: str


# Khởi tạo LLM – dùng gemini-2.0-flash để tránh quota
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=api_key,
)


# 1. Planner Agent
def planner_agent(state: AgentStage):
    print("\n[Agent] Planner đang phân tích yêu cầu")
    user_query = state["user_query"]
    retry_count = state.get("evaluation_retry", 0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Bạn là trưởng nhóm điều phối (Planner Agent) cho hệ thống AI mail. "
         "Nhiệm vụ: đọc yêu cầu người dùng, lên kế hoạch, và viết câu truy vấn tốt nhất (tiếng Việt) "
         "để tìm kiếm trong cơ sở dữ liệu email. "
         "Nếu đây là lượt tìm lại (retry > 0), hãy dùng từ khóa rộng hơn hoặc hướng khác."),
        ("human",
         "Yêu cầu: {query}\nSố lần tìm lại: {retry}\n"
         "Trả về JSON với hai trường:\n"
         "1. 'plan': Mô tả ngắn kế hoạch.\n"
         "2. 'refined_query': Câu truy vấn tối ưu.")
    ])

    structured_llm = llm.with_structured_output(PlannerOutput)
    result = (prompt | structured_llm).invoke({"query": user_query, "retry": retry_count})
    return result.model_dump()


# 2. Retrieval Node
def retrieval_node(state: AgentStage):
    account_id = state["account_id"]
    query = state["refined_query"]
    print(f"[RAG] Đang tìm kiếm cho account ID {account_id}: '{query}'")
    docs = retrieve_email(account_id=account_id, query=query, top_k=5)
    return {"retrieved_docs": docs}


# 3. Classifier Agent – phân loại + cập nhật DB
def classifier_agent(state: AgentStage):
    print("\n[Agent] Classifier đang phân loại email")
    email_id = state.get("email_id")
    user_query = state.get("user_query", "")
    docs = state.get("retrieved_docs", [])

    # Ưu tiên dùng nội dung email gốc nếu có, fallback về docs RAG
    if user_query:
        context = user_query
    elif docs:
        context = "\n---\n".join([d.page_content for d in docs])
    else:
        context = ""

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Bạn là Chuyên gia Phân loại (Classifier Agent). Phân tích email để xác định:\n"
         "- Category: Work, Personal, Finance, Spam, Support, hoặc Update.\n"
         "- Priority: High, Medium, hoặc Low.\n"
         "Trả về JSON với 'category' và 'priority'."),
        ("human", "Nội dung email:\n{context}")
    ])

    structured_llm = llm.with_structured_output(ClassifierOutput)
    result = (prompt | structured_llm).invoke({"context": context})

    # Cập nhật DB nếu có email_id
    if email_id:
        db = SessionLocal()
        try:
            db_email = db.query(Email).filter(Email.id == email_id).first()
            if db_email:
                db_email.category = result.category
                db_email.priority = result.priority
                db.commit()
                print(f"[DB] Cập nhật Email ID {email_id} → [{result.category} | {result.priority}]")
        except Exception as e:
            db.rollback()
            print(f"❌ [DB Error] Không thể cập nhật nhãn: {e}")
        finally:
            db.close()

    return result.model_dump()


def batch_classify_emails(account_id: int, only_unknown: bool = True, limit: int = 20) -> dict:
    """Classify a batch of stored emails for one Gmail account."""
    db = SessionLocal()
    try:
        query = db.query(Email).filter(Email.gmail_account_id == account_id)
        if only_unknown:
            query = query.filter(
                (Email.category == None)
                | (Email.category == "Unknown")
                | (Email.priority == None)
                | (Email.priority == "Unknown")
            )

        emails = query.order_by(Email.created_at.desc()).limit(limit).all()
        if not emails:
            return {"classified": 0, "results": []}

        email_blocks = []
        for email in emails:
            content = email.body or email.snippet or ""
            email_blocks.append(
                f"ID: {email.id}\n"
                f"Subject: {email.subject or ''}\n"
                f"Sender: {email.sender or ''}\n"
                f"Content: {content[:1200]}"
            )

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ban la chuyen gia phan loai email. Hay phan loai tung email theo:\n"
             "- category: Work, Personal, Finance, Spam, Support, Update\n"
             "- priority: High, Medium, Low\n"
             "Chi tra ve JSON dung schema, giu dung ID email duoc cung cap."),
            ("human", "Danh sach email can phan loai:\n\n{emails}")
        ])

        structured_llm = llm.with_structured_output(BatchClassifyOutput)
        result = (prompt | structured_llm).invoke({
            "emails": "\n\n---\n\n".join(email_blocks)
        })

        by_id = {email.id: email for email in emails}
        updated = 0
        output_rows = []
        for item in result.results:
            db_email = by_id.get(item.id)
            if not db_email:
                continue
            db_email.category = item.category
            db_email.priority = item.priority
            updated += 1
            output_rows.append(item.model_dump())

        db.commit()
        print(f"[BatchClassify] Account {account_id}: classified {updated} emails.")
        return {"classified": updated, "results": output_rows}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# 4. Response Agent – tạo bản thảo (đã tích hợp style + guardrail vào prompt)

def response_agent(state: AgentStage):
    print("\n[Agent] Response Agent đang làm việc...")

    feedback = state.get("user_feedback") or state.get("feedback")
    current_draft = state.get("current_draft") or state.get("raw_draft")
    user_query = state["user_query"]
    docs = state.get("retrieved_docs", [])
    category = state.get("category", "Work")
    priority = state.get("priority", "Medium")

    # ── Nhánh chỉnh sửa bản thảo cũ ──
    if feedback and current_draft:
        print("-> Nhánh: Chỉnh sửa bản thảo theo yêu cầu...")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email nâng cao. Sửa đổi bản thảo dựa trên feedback của người dùng. "
             "Giữ lại thông tin đúng từ thư gốc. CHỈ dùng thông tin có trong email gốc, không bịa đặt. "
             "Viết email hoàn chỉnh, lịch sự, chuyên nghiệp bằng tiếng Việt."),
            ("human",
             "Email gốc / Ngữ cảnh:\n{email_content}\n\n"
             "Bản thảo hiện tại:\n{current_draft}\n\n"
             "Yêu cầu chỉnh sửa: {feedback}\n\n"
             "Viết lại bản thảo hoàn chỉnh:")
        ])
        result = (prompt | llm).invoke({
            "email_content": user_query,
            "current_draft": current_draft,
            "feedback": feedback
        })

    # ── Nhánh phản hồi tự động 1 email với RAG ──
    elif len(docs) > 0 and ("Người gửi:" in user_query or "Tiêu đề:" in user_query):
        context = "\n---\n".join([d.page_content for d in docs])
        print(f"-> Nhánh: TỰ ĐỘNG PHẢN HỒI EMAIL (RAG hỗ trợ {len(docs)} tài liệu)...")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email chuyên nghiệp cấp cao. Soạn email phản hồi dựa trên email của đối tác "
             "và tài liệu lịch sử trong hệ thống.\n"
             "QUY TẮC QUAN TRỌNG:\n"
             "1. CHỈ dùng thông tin có trong email gốc hoặc tài liệu ngữ cảnh. Không bịa đặt số liệu, tên, ngày tháng.\n"
             "2. Nếu không có đủ thông tin, hãy viết email hỏi lại đối tác một cách lịch sự.\n"
             "3. Viết hoàn chỉnh: tiêu đề (Subject), lời chào, nội dung, lời kết.\n"
             f"4. Phong cách phù hợp với danh mục [{category}] và độ ưu tiên [{priority}]."),
            ("human",
             "Email đối tác:\n{user_query}\n\n"
             "Tài liệu hỗ trợ từ hệ thống:\n{context}\n\n"
             "Viết email phản hồi hoàn chỉnh bằng tiếng Việt:")
        ])
        result = (prompt | llm).invoke({"context": context, "user_query": user_query})

    # ── Nhánh tìm kiếm RAG (luồng chat) ──
    elif len(docs) > 0:
        context = "\n---\n".join([d.page_content for d in docs])
        print(f"-> Nhánh: TÌM KIẾM RAG và TÓM TẮT ({len(docs)} tài liệu)...")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email thông minh. Sử dụng thông tin trong Ngữ cảnh để trả lời yêu cầu. "
             "Không bịa đặt thông tin không có trong ngữ cảnh."),
            ("human", "Ngữ cảnh:\n{context}\n\nYêu cầu: {query}\n\nPhản hồi bằng tiếng Việt:")
        ])
        result = (prompt | llm).invoke({"context": context, "query": user_query})

    # ── Nhánh không có RAG ──
    else:
        print("-> Nhánh: Soạn mới trực tiếp (không có tài liệu RAG)...")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email chuyên nghiệp. Soạn email phản hồi lịch sự, trang trọng bằng tiếng Việt. "
             "CHỈ dùng thông tin có trong email được cung cấp."),
            ("human", "Email cần phản hồi:\n{email_content}\n\nViết email phản hồi hoàn chỉnh:")
        ])
        result = (prompt | llm).invoke({"email_content": user_query})

    return {
        "raw_draft": result.content,
        "final_response": result.content,
    }


# 5. Style Agent 
def style_agent(state: AgentStage):
    print("\n[Agent] Style đang hoàn thiện văn phong...")
    raw_draft = state["raw_draft"]
    category = state.get("category", "Work")
    priority = state.get("priority", "Medium")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Bạn là Biên tập viên Email. Tinh chỉnh văn phong cho mượt mà, chuyên nghiệp. "
         "Đảm bảo có Subject và lời chào. Không thêm thông tin mới. "
         f"Danh mục: {category} | Độ ưu tiên: {priority}."),
        ("human", "Bản thảo:\n{draft}\n\nTrả về bản đã tinh chỉnh:")
    ])

    result = (prompt | llm).invoke({"draft": raw_draft})
    return {"final_response": result.content}


class FastReplyOutput(BaseModel):
    category: str = Field(description="Work | Personal | Finance | Spam | Support | Update")
    priority: str = Field(description="High | Medium | Low")
    reply_email: str = Field(description="Nội dung email phản hồi hoàn chỉnh")


def fast_reply_email(
    account_id: int,
    email_id: int,
    sender: str,
    subject: str,
    body: str,
    user_feedback: str = None,
    current_draft: str = None,
) -> dict:
    # Bước 1: RAG retrieval - dùng subject làm query (không cần LLM Planner)
    rag_context = ""
    try:
        query = subject or body[:200] if body else ""
        if query:
            docs = retrieve_email(account_id=account_id, query=query, top_k=3)
            if docs:
                rag_context = "\n---\n".join([d.page_content for d in docs])
                print(f"[FastPath] RAG tìm được {len(docs)} tài liệu hỗ trợ.")
    except Exception as e:
        print(f"[FastPath] RAG không khả dụng: {e}. Tiếp tục không có ngữ cảnh.")

    email_context = f"Người gửi: {sender}\nTiêu đề: {subject}\nNội dung: {body}"

    # Bước 2: Gọi LLM 1 lần - classify + soạn thư + style
    if user_feedback and current_draft:
        # Nhánh chỉnh sửa bản thảo cũ
        print("[FastPath] Chỉnh sửa bản thảo theo feedback...")
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email chuyên nghiệp. Sửa bản thảo theo yêu cầu người dùng. "
             "CHỈ dùng thông tin từ email gốc, không bịa đặt. "
             "Trả về JSON: category (Work/Personal/Finance/Spam/Support/Update), "
             "priority (High/Medium/Low), reply_email (nội dung email hoàn chỉnh)."),
            ("human",
             "Email gốc:\n{email_context}\n\n"
             "Bản thảo hiện tại:\n{current_draft}\n\n"
             "Yêu cầu chỉnh sửa: {feedback}\n\n"
             "Tài liệu hỗ trợ:\n{rag_context}")
        ])
        result = (prompt | llm.with_structured_output(FastReplyOutput)).invoke({
            "email_context": email_context,
            "current_draft": current_draft,
            "feedback": user_feedback,
            "rag_context": rag_context or "Không có tài liệu hỗ trợ.",
        })
    else:
        # Nhánh tạo phản hồi mới
        print("[FastPath] Soạn phản hồi mới...")
        rag_section = f"\nTài liệu lịch sử hỗ trợ:\n{rag_context}" if rag_context else ""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Bạn là Trợ lý Email chuyên nghiệp cao cấp. Nhiệm vụ:\n"
             "1. Phân loại email (category, priority)\n"
             "2. Soạn email phản hồi hoàn chỉnh: Subject, lời chào, nội dung, lời kết - bằng tiếng Việt\n"
             "QUY TẮC: CHỈ dùng thông tin có trong email gốc. Không bịa số liệu, ngày tháng, tên.\n"
             "Trả về JSON: category, priority, reply_email."),
            ("human",
             "Email cần phản hồi:\n{email_context}"
             "{rag_section}")
        ])
        result = (prompt | llm.with_structured_output(FastReplyOutput)).invoke({
            "email_context": email_context,
            "rag_section": rag_section,
        })

    # Bước 3: Cập nhật DB
    if email_id:
        db = SessionLocal()
        try:
            db_email = db.query(Email).filter(Email.id == email_id).first()
            if db_email:
                db_email.category = result.category
                db_email.priority = result.priority
                db.commit()
                print(f"[DB] Cập nhật Email {email_id} → [{result.category} | {result.priority}]")
        except Exception as e:
            db.rollback()
            print(f"❌ [DB] Lỗi cập nhật: {e}")
        finally:
            db.close()

    return {
        "category": result.category,
        "priority": result.priority,
        "answer": result.reply_email,
    }



