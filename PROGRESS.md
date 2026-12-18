# Checklist Tiến độ Đồ án — `neuro-symbolic-xai-qa` (DS310)

> Cập nhật theo kết quả chạy thực tế trong `logs/` và `outputs/`.

---

## Giai đoạn 0 — Cấu trúc Repo & Hạ tầng dùng chung
- [x] Chuẩn hóa cấu trúc thư mục (`meta/plan/`, `meta/paper/`, `data/processed/`, `src/`, `notebooks/`, `scripts/`, `logs/`, `outputs/`).
- [x] Phân tích baseline cuộc thi (`logs/baseline/exact_eval_round1/2`) $\rightarrow$ xuất bảng & hình `baseline_*`.
- [x] Xây dựng Unified LLM Backend (`src/llm/backend.py`) hỗ trợ cả `vllm` (Colab L4) và `transformers` (Colab T4).
- [x] Xây dựng khối sinh bảng & biểu đồ (`src/reporting/make_tables_figures.py`) xuất `.csv`, `.md`, `.tex`, `.png` ra `outputs/`.
- [x] Kiểm thử `Z3KBVerifier` local (`ALL 9 STAGE-3 Z3 VERIFIER SELF-TESTS PASSED!`).
- [ ] Push toàn bộ repo lên GitHub (`neuro-symbolic-xai-qa`).

---

## Giai đoạn 1 — Phần 1: Tìm tập tiên đề hỗ trợ (`src/premise_selection/`)
- [x] Cài đặt 4 phương pháp: `native_llm.py`, `nl_guided.py`, `fol_mus.py`, `neuro_symbolic.py`.
- [x] Chạy baseline local **NL-guided (TF-IDF + Entity)**:
  - `dev_100` (200 câu): `Precision = 53.99%`, `Recall = 83.57%`, `F1 = 60.66%`, `EM = 4.50%`.
  - `test_type1_50` (50 câu): `Precision = 62.20%`, `Recall = 84.84%`, `F1 = 67.58%`.
- [ ] Chạy trên Colab (`notebooks/exp1_premise_selection.ipynb`) với **Qwen3.5-4B** cho `Native LLM`.
- [ ] Gắn QLoRA `best_adapter` (`NL2FOLZ3Pipeline`) để chạy **FOL UNSAT Core**, **FOL MUS**, và **Neuro-Symbolic** trên `dev_100` & `test_type1_50`.
- [ ] Phân tích lỗi chi tiết (`wrong_premises_used`, ca `Uncertain`) từ các file `.jsonl` trong `logs/premise_selection/`.

---

## Giai đoạn 2 — Phần 2: Luồng giải, Kiểm chứng & Giải thích (`src/verifier/` + `src/reasoning/`)
- [x] Cài đặt bộ kiểm chứng dùng chung `FoVer` (`src/verifier/fover_verifier.py`).
- [x] Cài đặt 4 cấu hình: **A (`Pure NL CoT`)**, **B (`Symbolic Trace`)**, **C (`Joint NL-FOL CoT`)**, **D (`Verified Refinement`)**.
- [x] Chạy baseline local **B. Symbolic Trace (No-LLM)** trên `dev_100` (100 records):
  - `Step Validity = 28.0%`, `Proof Validity = 28.0%`, `Premise Coverage = 25.45%`.
  - *(Lý do: luật forward-chaining đơn giản chỉ giải được ~28% cấu trúc FOL chuẩn; các ca lượng từ lồng/đa ngôi/phủ định cần đến LLM/SLM ở C & D).*
- [ ] Chạy trên Colab (`notebooks/exp2_reasoning_explain.ipynb`) đủ 4 cấu hình **A, B, C, D** trên `dev_100` (100 records) với `Qwen3.5-4B` + `bert-score`.
- [ ] Chấm bổ sung `LLM-as-a-Judge` (`Faithfulness`, `Completeness`, `Coherence`, `Answer Consistency`) từ `.jsonl`.

---

## Giai đoạn 3 — Tổng hợp Báo cáo & Mở rộng Portfolio
- [ ] Chạy lại `python src/reporting/make_tables_figures.py` để cập nhật toàn bộ bảng `.tex` và hình `.png` vào `outputs/`.
- [ ] Hoàn thiện báo cáo cuối kỳ DS310 (dựa trên số liệu trong `outputs/tables/*.tex` và `outputs/figures/*.png`).
- [ ] *(Mở rộng sau đồ án)* Triển khai `src/task2_physics/` cho Task 2 (Giải lý & công thức) để hoàn thiện portfolio GitHub.
