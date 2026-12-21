# Đặc tả Triển khai & Đo đạc — Phase 2B (Reasoning Trace, Formal Verification & Explanation)

> **Phạm vi:** Subtask 2 của đồ án `neuro-symbolic-xai-qa` (DS310) — xây dựng chuỗi suy luận có cấu trúc, kiểm chứng hình thức từng bước và sinh lời giải thích trung thực, kèm quy trình đánh giá đa tầng.  
> **Tài liệu nền:** `meta/paper/Logical_QA_Reasoning_and_Explanation_Algorithms.pdf` (`SymbCoT`, `SymBa`, `Explanation-Refiner`, `FoVer`, `LogicTree`).

---

## 1. Mục tiêu & Hợp đồng Dữ liệu (Data Contract)

### 1.1. Hai chế độ đầu vào thực nghiệm
1. **Chế độ Oracle (Đánh giá cô lập Subtask 2):**
   * Đầu vào lấy từ `data/processed/dev_100_records_fixed.json` (100 records chuẩn hóa).
   * Dùng `gold_idx` (0-indexed từ `idx[0]`) và `answers[0]` để loại bỏ nhiễu do lỗi chọn nhầm tiên đề ở Subtask 1, cho phép so sánh công bằng 4 thuật toán giải thích `A / B / C / D`.
2. **Chế độ End-to-End (Ghép nối Phase 2A $\rightarrow$ Phase 2B):**
   * Lấy `premises_used` và `answer` dự đoán từ hệ thống tốt nhất của Phase 2A (**`5. Neuro-Symbolic (Proposed)`**) trong log `exp1` (`dev100` và `test50`).
   * Đưa qua cấu hình tốt nhất của Phase 2B (dự kiến `D. Verified Refinement`) để đo mức lan truyền lỗi (*error propagation*) và tính hoàn chỉnh của toàn bộ pipeline.

### 1.2. Cấu trúc đầu ra chuẩn cho mỗi mẫu (`.jsonl`)
Mỗi cấu hình lưu 1 file `.jsonl` tại `logs/explanation/<split>/<method>.jsonl` (bên cạnh file tổng hợp `logs/explanation/<split>_summary.json`), mỗi dòng gồm:
* `method`: tên cấu hình (`A_pure_nl_cot`, `B_symbolic_trace`, `C_joint_nl_fol_cot`, `D_verified_refinement`).
* `query`, `gold_answer`, `predicted_answer`, `gold_premises_used`, `selected_premises`.
* `steps`: danh sách các bước suy luận có cấu trúc:
  ```json
  {
    "step_id": "D1",
    "sources": ["P0", "P2"],
    "conclusion_fol": "...",
    "conclusion_nl": "..."
  }
  ```
* `explanation`: đoạn văn giải thích tự nhiên nối các bước theo đúng trình tự hợp lệ (với ca `Unknown/Uncertain`, phải nêu điều kiện còn thiếu hoặc lý do không kéo theo thay vì dựng chứng minh khẳng định).
* `verification`: kết quả trả về từ `verify_trace(...)` (`step_validity_rate`, `proof_validity`, `premise_coverage`, `errors`).
* `gold_explanation`: lời giải thích chuẩn từ dataset để đối chiếu.

---

## 2. Khung Kiến thức & 5 Giả thuyết Thực nghiệm

### 2.1. Khung Kiến thức 3 trục
1. **Biểu diễn & Dẫn xuất:** Thuần NL vs. cặp song song `(NL, FOL)` (`SymbCoT`, ACL 2024) vs. đồ thị dẫn xuất `Derivation HashMap` và sắp xếp topo (`SymBa`, NAACL 2025; `LogicTree`, EMNLP 2025).
2. **Kiểm chứng & Tinh chỉnh:** Tách bộ sinh và bộ kiểm chứng (`FoVer`, TACL 2025) kết hợp vòng lặp phản hồi lỗi từ prover (`Explanation-Refiner`, EMNLP 2024) dưới ràng buộc chặt của EXACT: **không bổ sung tri thức ngoài tập tiên đề đã chọn**.
3. **Điểm mù cần kiểm soát:** (a) Symbolic thuần túy không phủ hết FOL phức tạp (lượng từ lồng, phủ định, tuyển `OR`); (b) Khoảng cách `NL–FOL Alignment` khi cùng một SLM tự sinh cả `conclusion_nl` và `conclusion_fol`.

### 2.2. Khung Giả thuyết ($H_1 \dots H_5$)
* **$H_1$ (Vai trò neo NL+FOL — `C` vs `A`):** Cung cấp cặp `(NL, FOL)` kèm ID tiên đề (`C`) giúp tăng `Step Validity`, `Proof Validity` và `Premise Coverage` so với thuần NL (`A`), nhưng có thể đánh đổi nhẹ độ mượt ngôn ngữ (`BERTScore` / `Coherence`).
* **$H_2$ (Đánh đổi Độ chuẩn vs. Độ phủ — `B` vs `C/D`):** `Symbolic Trace` (`B`) đảm bảo tính hợp lệ trên các bước giải được bằng rule Horn/forward-chaining, nhưng bị giới hạn nặng về độ phủ toàn cục trên `dev_100` *(baseline local không LLM mới đạt `28.0%` Proof Validity và `25.45%` Premise Coverage)*.
* **$H_3$ (Tác động của Vòng lặp `FoVer` — `D` vs `C`):** Phản hồi lỗi cụ thể từ Z3 (`D`, `max_iters=2`) cải thiện `Proof Validity` và `Faithfulness` so với `C`, với điều kiện SLM (`Qwen3.5-4B`) hiểu đúng thông báo lỗi và không làm hỏng cấu trúc JSON khi sửa.
* **$H_4$ (Lệch pha NL–FOL):** Tồn tại các mẫu đạt `Proof Validity = 100%` trên Z3 nhưng vẫn bị `LLM-as-a-Judge` chấm thấp ở `Faithfulness` hoặc `Answer Consistency` do `conclusion_nl` và `conclusion_fol` không khớp nghĩa.
* **$H_5$ (Lan truyền lỗi End-to-End):** Khi thay `Oracle` bằng đầu ra của `5. Neuro-Symbolic (Proposed)` từ Phase 2A (`67.08%` Premise F1 trên `dev100`, `90.39%` trên `test50`), chất lượng giải thích của `D` giảm tương ứng với độ thiếu tiên đề, nhưng `FoVer` giúp phát hiện ca thiếu bằng chứng thay vì bịa lập luận.

---

## 3. Đặc tả Triển khai 4 Cấu hình Đối sánh

Cùng sử dụng 1 backbone LLM (`Qwen/Qwen3.5-4B`, 4-bit qua `src/llm/backend.py`) để so sánh công bằng:

| Cấu hình | Hàm trong `src/reasoning/trace_builder.py` | Cơ chế hoạt động |
| :--- | :--- | :--- |
| **A. Pure NL CoT** | `run_pure_nl_cot` | SLM chỉ nhận các tiên đề NL (`P_i`), tự sinh các bước và `explanation` bằng ngôn ngữ tự nhiên. |
| **B. Symbolic Trace** | `build_symbolic_derivation_trace` + `run_symbolic_trace` | Dùng Z3 suy diễn tất định từ `premises_fol` để dựng `Derivation HashMap` (`D_k <- [sources]`), sau đó SLM chỉ đóng vai trò **verbalizer** diễn đạt lại sang NL. |
| **C. Joint NL-FOL CoT** | `run_joint_nl_fol_cot` | Dựa theo `SymbCoT`: SLM nhận song song `(NL, FOL)` và ID `P_i`, sinh JSON gồm `steps` (`step_id`, `sources`, `conclusion_fol`, `conclusion_nl`) và `explanation`. |
| **D. Verified Refinement** | `run_verified_refinement` | Chạy `C` $\rightarrow$ kiểm tra bằng `verify_trace` (`src/verifier/fover_verifier.py`) $\rightarrow$ nếu có lỗi, gửi danh sách `errors` từ Z3 cho SLM sửa đúng bước lỗi tối đa `max_iters=2` vòng (không thêm tri thức ngoài). |

### Lưu ý kỹ thuật khi triển khai trên GPU (`exp2_reasoning_explain.ipynb`)
* **Ghi log chi tiết:** Ngoài `dev100_summary.json`, cần lưu đầy đủ 4 file `.jsonl` (`a_pure_nl_cot.jsonl`, `b_symbolic_trace.jsonl`, `c_joint_nl_fol_cot.jsonl`, `d_verified_refinement.jsonl`) và nhánh End-to-End (`e2e_verified_refinement.jsonl`) để phục vụ phân tích lỗi và chấm `LLM-as-a-Judge` độc lập.
* **Tách LoRA khi ghép End-to-End:** Nếu chạy chung phiên với model đã gắn LoRA `NL2FOL` của Phase 2A, dùng `model.disable_adapter()` trước khi chạy Phase 2B để giữ nguyên khả năng tuân thủ JSON và diễn đạt tự nhiên của `Qwen3.5-4B` gốc mà không tốn thêm VRAM.
* **Báo cáo tự động:** Xuất bảng và biểu đồ qua `src/reporting/make_tables_figures.py` (`explain_*.csv/.md/.tex/.png`).

---

## 4. Quy trình Đo đạc & Đánh giá 3 Tầng (`src/evaluation/eval_explanation.py`)

### Tầng 1 — Độ chuẩn Hình thức (Formal Verification via `FoVer`)
Thực thi độc lập bằng `verify_step` và `verify_trace` trong `src/verifier/fover_verifier.py`:
1. Kiểm tra `all_sources_previously_accepted(sources)` (chống nhảy cóc hoặc tự tham chiếu vòng).
2. Kiểm tra tính nhất quán nguồn $\text{SAT}(\text{sources})$ (chống mâu thuẫn tiền đề qua `__VerifyDummyAtom__`).
3. Kiểm tra tính kéo theo $\text{Z3.check}(\text{sources} + [\neg \text{conclusion}]) == \text{UNSAT}$ (`ENTAILED`).

Ba chỉ số đầu ra (%):
* **Step-wise Logical Validity (`step_validity`):** Trung bình tỉ lệ bước hợp lệ trên mỗi mẫu.
* **Proof Validity Rate (`proof_validity`):** Tỉ lệ mẫu có ít nhất 1 bước và **100% các bước đều hợp lệ** (không có bất kỳ lỗi nào).
* **Premise Coverage (`premise_coverage`):** Tỉ lệ các chỉ số trong `gold_premises_used` được sử dụng thực tế trong chuỗi `sources` của trace.

### Tầng 2 — Độ tương đồng Ngữ nghĩa Bề mặt (`BERTScore F1`)
* Hàm `compute_bertscore_f1` tính điểm $F_1$ của `bert-score` (`lang="en"`) giữa `explanation` dự đoán và `gold_explanation` (có fallback `_token_f1` khi chạy môi trường không có `bert-score`).
* **Quy ước diễn giải:** Chỉ dùng làm chỉ số phụ đo mức độ khớp từ vựng/diễn đạt với đáp án mẫu, **không dùng làm thước đo tính đúng logic**.

### Tầng 3 — Quy trình Chuẩn hóa `LLM-as-a-Judge`

Để kết quả đánh giá bằng LLM có giá trị học thuật và tránh thiên vị, quy trình chấm phải tách khỏi bước sinh (`exp2`) và chạy trên các file `.jsonl` đã lưu theo 4 quy tắc:

1. **Độc lập giữa Judge và Generator (Chống *Self-Evaluation Bias*):**
   * Không dùng chính `Qwen3.5-4B` để tự chấm các cấu hình A/B/C/D. Sử dụng một model mạnh hơn và độc lập (ví dụ `Qwen >= 14B/32B` hoặc LLM đánh giá riêng) với `temperature = 0.0`.
2. **Ẩn danh cấu hình (Blind Evaluation):**
   * Prompt gửi cho Judge chỉ chứa `Premises`, `Question`, `Gold Answer`, `Predicted Answer` và `Explanation` — tuyệt đối không chứa tên phương pháp (`A/B/C/D`) hay thông tin `FoVer`.
3. **Rubric Neo Điểm 1–5 + *Chain-of-Thought Judging*:**
   Judge bắt buộc xuất 1–2 câu `rationale` phân tích lỗi trước khi cho điểm JSON trên 4 tiêu chí:
   * **`Faithfulness` (1–5):**
     * `5`: Mọi khẳng định đều bám sát `P_i`, 0 giả thiết ngoài đề.
     * `3`: Đúng hướng chính nhưng có 1 liên kết ngầm chưa được nêu trong tiên đề.
     * `1`: Bịa sự kiện/quy luật ngoài đề hoặc mâu thuẫn với tiên đề.
   * **`Completeness` (1–5):**
     * `5`: Đủ mọi bước trung gian từ tiên đề đến kết luận (hoặc chỉ rõ điều kiện thiếu với ca `Unknown`).
     * `3`: Thiếu 1 bước trung gian hoặc bỏ sót một nhánh điều kiện phụ.
     * `1`: Nhảy thẳng từ câu hỏi sang đáp án, thiếu hầu hết chuỗi suy luận.
   * **`Coherence` (1–5):**
     * `5`: Trình tự logic, rõ ràng, đọc tự nhiên.
     * `3`: Hiểu được nhưng câu văn rời rạc hoặc lặp ý.
     * `1`: Lộn xộn, mâu thuẫn câu trước với câu sau.
   * **`Answer Consistency` (1–5):**
     * `5`: Lập luận dẫn thẳng tới đúng `Predicted Answer`.
     * `3`: Lập luận hơi mơ hồ ở bước chốt đáp án.
     * `1`: Giải thích một đằng nhưng `Predicted Answer` một nẻo.
4. **Đối chiếu Bổ sung (Pairwise A/B & Human Alignment):**
   * **Pairwise A/B (đảo vị trí 2 lượt):** So trực tiếp `C` vs `D` (và `A` vs `D`) theo 2 lượt `[X, Y]` và `[Y, X]` để khử *Position Bias*; chỉ ghi nhận thắng khi nhất quán cả 2 lượt.
   * **Human–Judge Alignment:** Lấy ngẫu nhiên **20–30 mẫu** từ tập `dev_100` để tác giả tự chấm tay theo đúng rubric trên, sau đó tính hệ số tương quan (Spearman $\rho$) với điểm của Judge nhằm kiểm chứng độ tin cậy của thang đo tự động.
