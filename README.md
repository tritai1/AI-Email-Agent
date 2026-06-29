# AI Email Agent

AI Email Agent là hệ thống trợ lý email thông minh giúp người dùng kết nối Gmail, đồng bộ email, phân loại email tự động, tìm kiếm theo ngữ cảnh bằng RAG và tạo phản hồi email chuyên nghiệp bằng AI. Dự án kết hợp FastAPI, Gmail API, MySQL, FAISS, LangChain, LangGraph và Gemini để xây dựng một workflow xử lý email từ đầu đến cuối.

## Mục Lục

- [Tổng Quan](#tổng-quan)
- [Tính Năng Chính](#tính-năng-chính)
- [Kiến Trúc Hệ Thống](#kiến-trúc-hệ-thống)
- [Hai Luồng Hoạt Động Chính](#hai-luồng-hoạt-động-chính)
- [Agent Workflow Và Các Node](#agent-workflow-và-các-node)
- [Cấu Trúc Dữ Liệu](#cấu-trúc-dữ-liệu)
- [Cấu Trúc Thư Mục](#cấu-trúc-thư-mục)
- [Công Nghệ Sử Dụng](#công-nghệ-sử-dụng)
- [Cài Đặt Và Chạy Dự Án](#cài-đặt-và-chạy-dự-án)
- [Biến Môi Trường](#biến-môi-trường)
- [API Chính](#api-chính)
- [RAG Pipeline](#rag-pipeline)
- [Bảo Mật Và Lưu Ý Vận Hành](#bảo-mật-và-lưu-ý-vận-hành)
- [Hướng Phát Triển](#hướng-phát-triển)

## Tổng Quan

Trong quá trình làm việc với email, người dùng thường phải đọc nhiều thư, xác định mức độ ưu tiên, tìm lại thông tin cũ và soạn phản hồi thủ công. AI Email Agent giải quyết bài toán này bằng cách biến hộp thư Gmail thành một không gian làm việc có AI hỗ trợ.

Hệ thống có ba năng lực cốt lõi:

1. **Đồng bộ và tổ chức email** từ Gmail vào MySQL.
2. **Tìm kiếm ngữ nghĩa bằng RAG** thông qua FAISS, BM25 và reranking.
3. **Tạo phản hồi email bằng AI** dựa trên email gốc và lịch sử email liên quan.

## Tính Năng Chính

- Đăng nhập Gmail bằng OAuth 2.0.
- Lưu thông tin tài khoản Gmail và token vào database.
- Đồng bộ email từ Gmail API về MySQL.
- Phân loại email theo `category` và `priority`.
- Xây dựng Vector Database riêng cho từng Gmail account.
- Tìm kiếm email bằng hybrid retrieval:
  - FAISS semantic search
  - BM25 keyword search
  - FlashRank reranking
- Tạo bản nháp phản hồi email bằng Gemini.
- Cho phép người dùng gửi feedback để AI chỉnh sửa bản nháp.
- Gửi email phản hồi trực tiếp qua Gmail API.
- Hỏi trực tiếp trên dữ liệu email bằng LangGraph Agent.
- Giao diện web một trang bằng HTML, CSS, JavaScript và Axios.

## Kiến Trúc Hệ Thống

```mermaid
flowchart LR
    User["Người dùng"] --> Frontend["Frontend<br/>HTML/CSS/JS"]
    Frontend --> API["FastAPI Backend"]

    API --> OAuth["Google OAuth 2.0"]
    API --> Gmail["Gmail API"]
    API --> MySQL["MySQL Database"]
    API --> RAG["RAG Layer"]
    API --> Agent["AI Agent Layer"]

    RAG --> FAISS["FAISS Vector DB"]
    RAG --> BM25["BM25 Retriever"]
    RAG --> Ranker["FlashRank Reranker"]
    RAG --> Embed["HuggingFace Embeddings<br/>all-MiniLM-L6-v2"]

    Agent --> Gemini["Google Gemini<br/>LangChain"]
    Agent --> Graph["LangGraph Workflow"]

    MySQL --> Users["users"]
    MySQL --> Accounts["gmail_accounts"]
    MySQL --> Emails["emails"]
```

### Vai Trò Các Thành Phần

| Thành phần | Vai trò |
|---|---|
| Frontend | Hiển thị dashboard email, account selector, panel AI, nút sync và gửi thư |
| FastAPI | Cung cấp API, điều phối OAuth, sync, RAG, agent và gửi email |
| Gmail API | Đọc email, lấy metadata, gửi email phản hồi |
| MySQL | Lưu user, Gmail account, email, category và priority |
| FAISS | Lưu vector embedding của email theo từng account |
| LangChain | Kết nối prompt, LLM, retriever và structured output |
| LangGraph | Điều phối luồng agent nhiều bước |
| Gemini | Phân loại email, tạo phản hồi, chỉnh văn phong và trả lời truy vấn |

## Hai Luồng Hoạt Động Chính

Dự án có hai luồng AI quan trọng:

1. **Luồng phản hồi tự động và gửi mail**
2. **Luồng hỏi trực tiếp qua RAG Agent và các node**

Ngoài ra, hệ thống còn có luồng nền để đồng bộ email và xây dựng dữ liệu RAG.

### 1. Luồng Chuẩn Bị Dữ Liệu

Luồng này đưa dữ liệu từ Gmail vào database và vector database để AI có ngữ cảnh xử lý.

```mermaid
flowchart TD
    A["User kết nối Gmail"] --> B["OAuth 2.0"]
    B --> C["Lưu GmailAccount vào MySQL"]
    C --> D["User bấm Đồng bộ email"]
    D --> E["Backend gọi Gmail API"]
    E --> F["Lấy danh sách messages"]
    F --> G{"Email đã tồn tại?"}
    G -- "Có" --> H["Bỏ qua"]
    G -- "Chưa" --> I["Lưu Email vào MySQL"]
    I --> J["Clean text"]
    J --> K["Chunking"]
    K --> L["Embedding"]
    L --> M["Lưu FAISS index theo account"]
    M --> N["Batch classify email"]
    N --> O["Frontend reload dashboard"]
```

### 2. Luồng Phản Hồi Tự Động Và Gửi Mail

Luồng này được dùng khi người dùng chọn một email cụ thể và muốn AI tạo phản hồi.

```mermaid
sequenceDiagram
    actor User
    participant UI as Frontend
    participant API as FastAPI
    participant DB as MySQL
    participant RAG as RAG Retriever
    participant AI as Gemini
    participant Gmail as Gmail API

    User->>UI: Chọn email
    UI->>API: GET /email-detail/{account_id}/{email_id}
    API->>DB: Lấy email gốc
    DB-->>API: Email detail
    API-->>UI: Hiển thị email

    User->>UI: Bấm "Tạo phản hồi AI"
    UI->>API: POST /agent/reply-selected/{account_id}
    API->>DB: Lấy sender, subject, body
    API->>RAG: Tìm email liên quan
    RAG-->>API: RAG context
    API->>AI: Email gốc + context
    AI-->>API: category, priority, reply_email
    API->>DB: Cập nhật category/priority
    API-->>UI: Trả bản nháp

    User->>UI: Chỉnh sửa hoặc gửi feedback
    UI->>API: POST /agent/reply-selected/{account_id}
    API->>AI: Feedback + current_draft
    AI-->>API: Bản nháp mới
    API-->>UI: Cập nhật draft

    User->>UI: Bấm "Gửi thư"
    UI->>API: POST /send-reply/{account_id}
    API->>DB: Lấy email gốc và GmailAccount
    API->>Gmail: Tạo MIME + gửi reply
    Gmail-->>API: sent_message_id, thread_id
    API-->>UI: Gửi thành công
```

Đặc điểm của luồng này:

- Dùng **Fast Path** thông qua hàm `fast_reply_email`.
- Không chạy toàn bộ LangGraph để giảm thời gian phản hồi.
- Vẫn sử dụng RAG để lấy email liên quan.
- AI trả về dữ liệu có cấu trúc gồm:
  - `category`
  - `priority`
  - `reply_email`
- Người dùng luôn có bước xem lại trước khi gửi mail thật.

### 3. Luồng Hỏi Trực Tiếp Qua RAG Agent

Luồng này được dùng khi người dùng nhập câu hỏi vào thanh tìm kiếm RAG trên giao diện.

```mermaid
flowchart TD
    A["User nhập câu hỏi"] --> B["POST /rag/agent/{account_id}"]
    B --> C["Khởi tạo Agent State"]
    C --> D["Planner Node"]
    D --> E["Retriever Node"]
    E --> F{"Có context không?"}
    F -- "Không" --> D
    F -- "Có" --> G["Classifier Node"]
    G --> H["Response Writer Node"]
    H --> I{"Guardrail OK?"}
    I -- "Không" --> H
    I -- "Có" --> J["Style Editor Node"]
    J --> K["Trả final_response về Frontend"]
```

Đặc điểm của luồng này:

- Chạy qua `email_agent_graph`.
- Có nhiều node xử lý tuần tự.
- Không gửi email thật.
- Phù hợp cho các câu hỏi như:
  - "Tóm tắt các email gần đây về tài chính"
  - "Có email nào cần phản hồi gấp không?"
  - "Tìm các email liên quan đến khách hàng X"

## Agent Workflow Và Các Node

LangGraph được dùng để điều phối luồng xử lý nhiều bước.

```mermaid
stateDiagram-v2
    [*] --> Planner
    Planner --> Retriever
    Retriever --> Planner: Không có context và còn retry
    Retriever --> Classifier: Có context hoặc hết retry
    Classifier --> ResponseWriter
    ResponseWriter --> ResponseWriter: Draft quá ngắn/rỗng
    ResponseWriter --> StyleEditor: Draft hợp lệ
    StyleEditor --> [*]
```

| Node | File | Vai trò |
|---|---|---|
| Planner Node | `backend/agents/nodes.py` | Phân tích câu hỏi và tạo `refined_query` |
| Retriever Node | `backend/agents/nodes.py` | Gọi RAG để lấy tài liệu email liên quan |
| Classifier Node | `backend/agents/nodes.py` | Phân loại category và priority |
| Response Writer Node | `backend/agents/nodes.py` | Sinh câu trả lời hoặc bản nháp phản hồi |
| Style Editor Node | `backend/agents/nodes.py` | Chỉnh văn phong cuối cùng |
| Evaluate Context Edge | `backend/agents/edges.py` | Quyết định retry planner hay đi tiếp |
| Guardrail Check Edge | `backend/agents/edges.py` | Kiểm tra draft rỗng/quá ngắn |

## Cấu Trúc Dữ Liệu

Hệ thống sử dụng MySQL thông qua SQLAlchemy. Các model chính nằm trong `backend/database/models.py`.

```mermaid
erDiagram
    users {
        int id PK
        string email UK
        string name
        datetime created_at
    }

    gmail_accounts {
        int id PK
        int user_id
        string gmail_address UK
        text access_token
        text refresh_token
        text token_uri
        text scopes
        datetime created_at
    }

    emails {
        int id PK
        int gmail_account_id
        string gmail_id UK
        string subject
        string sender
        text snippet
        text body
        string category
        string priority
        datetime created_at
    }

    users ||--o{ gmail_accounts : owns
    gmail_accounts ||--o{ emails : contains
```

> Lưu ý: Hiện tại model lưu `user_id` và `gmail_account_id` dưới dạng integer nhưng chưa khai báo `ForeignKey` trực tiếp trong SQLAlchemy model. Khi mở rộng production, nên bổ sung khóa ngoại, relationship và index.

## Cấu Trúc Thư Mục

```text
AI Email Agent/
├── backend/
│   ├── main.py
│   ├── api/
│   │   └── route.py
│   ├── agents/
│   │   ├── email_agent_graph.py
│   │   ├── nodes.py
│   │   └── edges.py
│   ├── database/
│   │   ├── models.py
│   │   ├── mysql.py
│   │   └── init_db.py
│   ├── gmail/
│   │   ├── oauth.py
│   │   └── gmail_reader.py
│   ├── rag/
│   │   ├── indexer.py
│   │   └── retriever.py
│   └── services/
│       └── sync_service.py
├── frontend/
│   └── index.html
├── vector_db/
│   ├── faiss_index_{account_id}/
│   └── faiss_index_{account_id}_docs.pkl
├── notebooks/
├── build_db.py
├── requirements.txt
└── README.md
```

### Ý Nghĩa Các Module

| Module | Mô tả |
|---|---|
| `backend/main.py` | Khởi tạo FastAPI app và CORS |
| `backend/api/route.py` | Định nghĩa toàn bộ API chính |
| `backend/gmail/oauth.py` | Tạo Google OAuth flow |
| `backend/gmail/gmail_reader.py` | Tạo Gmail service từ token |
| `backend/services/sync_service.py` | Đồng bộ email từ Gmail về MySQL |
| `backend/rag/indexer.py` | Tạo FAISS vector database |
| `backend/rag/retriever.py` | Truy xuất hybrid search và reranking |
| `backend/agents/nodes.py` | Định nghĩa agent nodes và fast reply |
| `backend/agents/email_agent_graph.py` | Biên dịch LangGraph workflow |
| `frontend/index.html` | Giao diện dashboard email và AI panel |

## Công Nghệ Sử Dụng

| Nhóm | Công nghệ |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, Axios |
| Database | MySQL, SQLAlchemy, PyMySQL |
| Gmail | Google API Client, Google Auth OAuthlib |
| AI/LLM | Google Gemini, LangChain |
| Agent | LangGraph |
| RAG | FAISS, BM25, FlashRank |
| Embedding | HuggingFace `all-MiniLM-L6-v2` |
| Data/Evaluation | NumPy, Pandas, RAGAS |

## Cài Đặt Và Chạy Dự Án

### 1. Tạo môi trường Python

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Cài dependency

```powershell
pip install -r requirements.txt
```

Nếu gặp lỗi thiếu package khi chạy RAG, kiểm tra các package quan trọng:

```powershell
python -c "import sentence_transformers; print('sentence-transformers ok')"
python -c "import faiss; print('faiss ok')"
```

### 3. Cấu hình database

Tạo database MySQL tương ứng với biến môi trường trong `.env`, sau đó chạy:

```powershell
python backend/database/init_db.py
```

### 4. Chạy backend

```powershell
python -m uvicorn backend.main:app --reload
```

Backend mặc định chạy tại:

```text
http://localhost:8000
```

### 5. Mở frontend

Mở file:

```text
frontend/index.html
```

Frontend đang gọi API tại:

```javascript
const BASE_URL = "http://localhost:8000";
```

Nếu backend chạy ở địa chỉ khác, cần cập nhật biến này trong `frontend/index.html`.

### 6. Build lại Vector DB cho tất cả account

```powershell
python build_db.py
```

## Biến Môi Trường

Tạo file `.env` tại thư mục gốc dự án.

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_mysql_user
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=your_database_name

GOOGLE_CLIENT_ID=your_google_client_id
GOOGLE_CLIENT_SECRET=your_google_client_secret
GOOGLE_REDIRECT_URI=http://localhost:8000/auth/callback

GOOGLE_API_KEY=your_google_gemini_api_key
```

### Google OAuth Scopes

Hệ thống dùng các scope:

```text
https://www.googleapis.com/auth/gmail.readonly
https://www.googleapis.com/auth/gmail.send
```

Các scope này cho phép:

- Đọc email để đồng bộ và tạo ngữ cảnh.
- Gửi email phản hồi qua Gmail API.

## API Chính

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/` | Health check |
| GET | `/auth/login` | Tạo URL đăng nhập Gmail |
| GET | `/auth/callback` | Nhận OAuth callback và lưu token |
| GET | `/accounts` | Lấy danh sách Gmail account đã kết nối |
| GET/POST | `/sync-emails/{account_id}` | Đồng bộ email, rebuild vector DB, phân loại email |
| GET | `/emails/{account_id}` | Lấy danh sách email của account |
| GET | `/email-detail/{account_id}/{email_id}` | Lấy chi tiết một email |
| POST | `/rag/agent/{account_id}` | Hỏi trực tiếp qua RAG Agent |
| POST | `/agent/reply-selected/{account_id}` | Tạo hoặc chỉnh sửa phản hồi AI cho email được chọn |
| POST | `/send-reply/{account_id}` | Gửi email phản hồi qua Gmail API |

## RAG Pipeline

RAG là phần giúp AI trả lời dựa trên dữ liệu email thật thay vì chỉ dựa vào kiến thức chung của model.

```mermaid
flowchart TD
    A["Email trong MySQL"] --> B["Clean text"]
    B --> C["Document format<br/>Subject + Sender + Body"]
    C --> D["RecursiveCharacterTextSplitter<br/>chunk_size=500<br/>overlap=50"]
    D --> E["Embedding<br/>all-MiniLM-L6-v2"]
    E --> F["FAISS Vector Store"]
    F --> G["Semantic Retriever"]
    A --> H["Pickle chunks"]
    H --> I["BM25 Retriever"]
    G --> J["Ensemble Retriever<br/>0.6 semantic + 0.4 keyword"]
    I --> J
    J --> K["FlashRank Reranker"]
    K --> L["Top documents làm context cho Gemini"]
```

### Cơ Chế Cache

- Embedding model được cache trong process qua `_embeddings_cache`.
- FAISS index được cache theo `account_id` qua `_faiss_cache`.
- Sau khi sync email mới và rebuild vector DB, hệ thống gọi `invalidate_cache(account_id)` để xóa cache cũ.

## Bảo Mật Và Lưu Ý Vận Hành

Hệ thống xử lý dữ liệu nhạy cảm như email cá nhân, access token, refresh token và nội dung phản hồi. Khi triển khai thực tế cần chú ý:

- Không commit file `.env`.
- Không commit `vector_db/` nếu dữ liệu email là dữ liệu thật.
- Mã hóa `access_token` và `refresh_token` trong database.
- Giới hạn CORS thay vì dùng `allow_origins=["*"]`.
- Thêm cơ chế session hoặc JWT để xác thực người dùng frontend.
- Kiểm tra `account_id` có thuộc về người dùng hiện tại trước khi thao tác.
- Lưu audit log cho hành động gửi email thật.
- Không gửi email tự động hoàn toàn nếu chưa có bước xác nhận của người dùng.

## Hạn Chế Hiện Tại

- Email body hiện chủ yếu dựa vào `snippet`, chưa parse đầy đủ MIME body.
- Database model chưa khai báo `ForeignKey` và relationship.
- Chưa có migration tool như Alembic.
- Chưa có test tự động.
- Frontend hiện là một file HTML lớn, chưa tách component/module.
- Vector DB được rebuild toàn bộ sau sync, chưa có incremental indexing.
- OAuth flow state đang lưu trong memory, sẽ mất khi restart server.

## Hướng Phát Triển

Các hướng cải tiến nên ưu tiên:

1. **Ổn định dữ liệu email**
   - Parse MIME body đầy đủ.
   - Lưu `thread_id`, label, timestamp Gmail thật.
   - Thêm index database cho `gmail_account_id`, `category`, `priority`.

2. **Nâng cấp backend**
   - Tách router theo domain: auth, accounts, emails, rag, replies.
   - Thêm service layer rõ ràng.
   - Dùng background job cho sync, indexing và batch classification.

3. **Nâng cấp bảo mật**
   - Mã hóa token.
   - Thêm authentication cho frontend.
   - Giới hạn CORS theo domain thật.

4. **Nâng cấp RAG**
   - Incremental indexing.
   - RAG evaluation bằng RAGAS.
   - Lưu nguồn context được dùng để giải thích câu trả lời.

5. **Nâng cấp frontend**
   - Tách HTML/CSS/JS.
   - Thêm cấu hình backend URL.
   - Thêm trạng thái job sync/index.
   - Hiển thị nguồn email mà AI đã dùng làm context.

## Tóm Tắt

AI Email Agent là một hệ thống ứng dụng AI thực tế cho quản lý email. Dự án không chỉ gọi LLM để sinh văn bản, mà còn xây dựng đầy đủ pipeline từ Gmail OAuth, đồng bộ dữ liệu, lưu trữ MySQL, vector search, hybrid retrieval, LangGraph agent và gửi email qua Gmail API.

Điểm mạnh của dự án nằm ở việc kết hợp hai cách xử lý:

- **Fast Reply Flow** cho phản hồi email nhanh.
- **Direct RAG Agent Flow** cho hỏi đáp và phân tích email theo ngữ cảnh.

Với các cải tiến về bảo mật, parse email body, background job và test tự động, dự án có thể phát triển thành một trợ lý email AI hoàn chỉnh cho sử dụng cá nhân hoặc nhóm nhỏ.
