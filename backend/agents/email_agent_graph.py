from langgraph.graph import StateGraph, START, END
from .nodes import AgentStage, planner_agent, retrieval_node, classifier_agent, response_agent, style_agent
from .edges import evaluate_context_edge, guardrail_check_edge

# 0: khởi tạo đồ thị graph
builder = StateGraph(AgentStage)

# 1: tạo các bước xử lí 
builder.add_node("planner", planner_agent)
builder.add_node("retriever", retrieval_node)
builder.add_node("classifier", classifier_agent)
builder.add_node("response_writer", response_agent)
builder.add_node("style_editor", style_agent)

# 3: nôi các bước cố định, kết nối luồng logic 
builder.add_edge(START, "planner")
builder.add_edge("planner", "retriever")

# - điều hướng dựa trên kết quả Rag (vong lặp số 1)
builder.add_conditional_edges( 
     "retriever",
     evaluate_context_edge,
     {
         "retry_planning": "planner", # rẽ nhánh planner nếu không tìm thấy data
         "continue_processing": "classifier" #rẽ nhán qua classifier nếu ok
     }
)
builder.add_edge("classifier", "response_writer")

# - Điều hướng dựa trên dộ thông tin an toàn ở vòng lặp thứ 2
builder.add_conditional_edges( 
     "response_writer", 
     guardrail_check_edge,
     {
         "rewrite_draft": "response_writer", # bắt viết lại nếu phát hiện bịa
         "approve": "style_editor" # văn bản ok chuyển qua chau truốt văn bản
     }
)

builder.add_edge("style_editor", END)

# 4: compile đồ thị thành ứng dụng chạy hoàn chinh (tạo ứng dụng)
email_agent_graph = builder.compile()