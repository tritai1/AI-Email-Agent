from .nodes import AgentStage


def evaluate_context_edge(state: AgentStage):
    docs = state.get("retrieved_docs", [])
    retry_count = state.get("evaluation_retry", 0)

    if not docs or len(docs) == 0:
        if retry_count < 1:  # Giảm từ 2 xuống 1 lần retry để tiết kiệm quota
            print(f"[Loop check] Không tìm thấy tài liệu phù hợp. Thử lại lần {retry_count + 1}...")
            return "retry_planning"
        else:
            print("[Loop check] Đã tìm lại quá giới hạn. Tiếp tục với dữ liệu trống.")
            return "continue_processing"

    print(f"[Loop check] Tìm thấy {len(docs)} tài liệu. Chuyển sang phân loại.")
    return "continue_processing"


def guardrail_check_edge(state: AgentStage):
    raw_draft = state.get("raw_draft", "")
    retry_count = state.get("guardrail_retry", 0)

    # Heuristic check: bản thảo quá ngắn hoặc rỗng thì yêu cầu viết lại
    if retry_count < 1 and (not raw_draft or len(raw_draft.strip()) < 50):
        print("[Guardrail] Bản thảo quá ngắn hoặc rỗng. Yêu cầu viết lại...")
        return "rewrite_draft"

    print("[Guardrail Passed] Bản thảo hợp lệ.")
    return "approve"