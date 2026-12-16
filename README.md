# neuro-symbolic-xai-qa

Hệ thống hỏi đáp có giải thích (**Neuro-Symbolic Explainable Question Answering**) kết hợp Ngôn ngữ tự nhiên (NL) và Logic hình thức (FOL/Z3).

## Kiến trúc hệ thống (2 Task)
- **Task 1 — Logical QA, Premise Selection & Verified Explanation *(Active — DS310)*:**
  - `src/logic/`, `src/pipeline/`: Dịch NL $\rightarrow$ FOL & giải bằng Z3 Spec v2.0 (`NL2FOLZ3Pipeline`).
  - `src/premise_selection/`: 4 phương pháp tìm tập tiên đề hỗ trợ (`native_llm`, `nl_guided`, `fol_mus`, `neuro_symbolic`).
  - `src/verifier/`: Bộ kiểm chứng từng bước bằng Z3 (`FoVer`-style `verify_step`).
  - `src/reasoning/`: 4 cấu hình dựng trace & giải thích (`pure_nl_cot`, `symbolic_trace`, `joint_nl_fol_cot`, `verified_refiner`).
- **Task 2 — Physics & Scientific Formula Reasoning *(Upcoming)*:**
  - `src/task2_physics/`: Mở rộng cho bài toán giải lý & công thức từng bước.

## Hạ tầng dùng chung
- `src/llm/`: Unified LLM backend hỗ trợ cả `vllm` (Colab L4) và `transformers` (Colab T4).
- `src/reporting/`: Sinh tự động bảng số liệu (`.csv`, `.md`, `.tex`) và biểu đồ (`.png`) từ `logs/` ra `outputs/`.
- `meta/plan/`, `meta/paper/`: Tài liệu đề cương và thuật toán tham chiếu.
