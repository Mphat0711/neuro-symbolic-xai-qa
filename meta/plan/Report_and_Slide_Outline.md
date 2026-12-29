# Neo Quy trình & Cấu trúc Báo cáo / Slide — `neuro-symbolic-xai-qa` (DS310)

> **Mục đích:** Tài liệu neo toàn bộ trục nội dung, cấu trúc báo cáo chuẩn ACL, cấu trúc slide thuyết trình (10 slides), và checklist ánh xạ từ code/dữ liệu vào từng mục báo cáo.

---

## 1. Trục Quy trình Xuyên suốt (1-Flow Anchor)

```text
[Dữ liệu sạch: dev_100_fixed, dev_50_audited (0% leak) & test_50]
        │
        ▼
(A) PHẦN CỐT LÕI — Vòng đầu EXACT 2026 (P1: Đáp án + P2: Tiên đề tối thiểu)
        │  • Hook: Native LLM đúng đáp án (54.5% / 80%) nhưng sai bằng chứng (18.14% / 15.98% F1)
        │  • Giải pháp: NL2FOL LoRA (Qwen3.5-4B) + Z3 / MUS / Neuro-Symbolic (Proposed)
        │
        ▼
(B) PHẦN MỞ RỘNG — Vòng sau (P3: Chuỗi Suy luận, Giải thích & Độ đo)
        │  • Sinh giải thích: Tái lập 4 cơ chế (A, B, C, D) + phương pháp bổ sung (Pre-Scaffolding)
        │  • Đo đạc P3: Bộ chấm Black-Box 2 Trục (Logic_Score via DAG+Z3 & Pedagogical_Score via CheckEval)
        │
        ▼
(C) THỰC NGHIỆM, PHÂN TÍCH LỖI & ĐỐI SÁNH
           • Core (P1+P2): dev100 / dev_50 & chốt 1 lần trên test_50
           • Extension (P3): Oracle vs. End-to-End trên dev_50 + Error Analysis (case studies)
```

---

## 2. Cấu trúc Báo cáo Chuẩn ACL (Empirical Analysis & Evaluation Study)

| Mục | Nội dung cốt lõi | Nguồn số liệu / Hình / Bảng ánh xạ |
| :--- | :--- | :--- |
| **Title & Abstract** | Framing *Empirical Study & Evaluation*: Bài toán EXACT (P1, P2, P3) $\rightarrow$ Nghịch lý *Right Answer for Wrong Reasons* $\rightarrow$ Hệ thống Core + Extension P3 $\rightarrow$ Kết quả chính & phát hiện lệch pha `NL–FOL`. | Tóm tắt số liệu từ `exp1` và `exp2` |
| **1. Introduction** | Đặt vấn đề *Unfaithfulness* của LLM (`80% Acc` vs `15.98% F1` trên `test50`). Tóm tắt 3 đóng góp: (1) Audit dữ liệu & Pipeline P1+P2; (2) Khảo sát đối sánh 4 cơ chế giải thích (+ mô-đun bổ sung); (3) Khung đo P3 2 trục & Error Analysis. | Log `exp1` (`test50`, `dev100`) |
| **2. Related Work** | 3 cụm: (i) Neuro-Symbolic QA & MUS; (ii) Reasoning Trace & Verification (`SymbCoT` ACL'24, `SymBa` NAACL'25, `LogicTree` EMNLP'25, `FoVer` TACL'25, `Explanation-Refiner` EMNLP'24); (iii) Explanation Evaluation (`Co-12`, `Jacovi & Goldberg` ACL'20, `EntailmentBank`, `VeriCoT`, `CheckEval` EMNLP'25, `ROSCOE` ICLR'23). | `meta/paper/Logical_QA_Reasoning_and_Explanation_Algorithms.pdf`, `meta/plan/P3_Explanation_Evaluation_Specification.md` |
| **3. Task Formulation & Data Curation** | Định nghĩa `YNU`, `MCQ`, `OE`; công thức P1, P2, `EXACT*`. Quy trình audit 126 câu ở `dev_100` $\rightarrow$ `dev_100_records_fixed.json`, tách `dev_50_audited.json` (`17 MCQ, 33 YNU` gồm `8 Uncertain`), tách rời `test_type1_50.json` và xác nhận **0% overlap** với tập train. | `data/dev_50_audited.json`, `data/processed/dev_100_records_fixed_audit.json`, `data/processed/test_type1_50.json` |
| **4. System Architecture** | **4.1. Vòng đầu (P1+P2):** `NL2FOL` LoRA (`Qwen3.5-4B`) + `Z3KBVerifier` + `FOL MUS` + `Neuro-Symbolic (Proposed)`.<br>**4.2. Mở rộng (P3):** Tái lập `A, B, C, D` (và phương pháp bổ sung `Pre-Inference Z3 Scaffolding` gắn vào `D`). | `src/pipeline/nl2fol_z3_pipeline.py`, `src/premise_selection/`, `src/reasoning/trace_builder.py`, `src/verifier/fover_verifier.py` |
| **5. P3 Evaluation Framework** | Kiến trúc **Black-Box 2 Trục**: Trục 1 `Logic_Score` (`LLM Flat Step Parser` $\mathcal{V}_{\text{closed}}$ + `Proof-DAG` + `Z3` trên `Gold FOL` độc lập) và Trục 2 `Pedagogical_Score` (`CheckEval` G1–G5 `Evidence-First`, `Cross-Family Judge`). | `meta/plan/P3_Explanation_Evaluation_Specification.md` (v2.1) |
| **6. Experimental Setup** | Backbone `Qwen/Qwen3.5-4B` (4-bit), GPU T4/Kaggle; kỷ luật tách `dev_50` (phát triển & chấm P3 Oracle + End-to-End) vs. `test_50` (chạy 1 lần cho P1+P2). | `notebooks/exp1_premise_selection.ipynb`, `notebooks/exp2_reasoning_explain.ipynb` |
| **7. Results & Analysis** | **7.1. Kết quả P1+P2 (`dev100`, `dev_50`, `test50`):** 5 phương pháp.<br>**7.2. Kết quả Sinh & Chấm P3 (`dev_50`):** So sánh `A, B, C, D` (+ mô-đun bổ sung) về `Logic_Score`, `Pedagogical_Score`, `BERTScore`, `avg_llm_calls`, `avg_latency_sec`, và `Oracle vs. End-to-End`. | `outputs/tables/`, `outputs/figures/` |
| **8. Error Analysis & Case Studies** | Phân tích định tính từ `.jsonl`: (1) `B` rỗng ~22% ở ca thiếu điều kiện/`Uncertain`; (2) `A, C` mắc ngụy biện *ONLY IF*; (3) `D` ở ca `Atlas server` minh chứng lệch pha `NL–FOL` (*Plausibility vs. Faithfulness*). | `result/logs/explanation/` |
| **9. Conclusion, Limitations & Future Work** | Chốt đóng góp chính; thẳng thắn nêu giới hạn (model 4B, công sức audit Gold FOL, lệch pha `NL–FOL`) và hướng mở rộng. | — |

---

## 3. Cấu trúc Slide Báo cáo (10 Slides — 10–12 phút)

1. **Slide 1 — Title & Context:** Tên đồ án, nhóm thực hiện, bài toán EXACT 2026 (P1, P2, P3).
2. **Slide 2 — Motivation (Hook):** Biểu đồ `Native LLM` (`80% Acc` vs `15.98% Premise F1`) $\rightarrow$ *"Trả lời đúng nhưng sai bằng chứng"*.
3. **Slide 3 — Data Audit & Split Hygiene:** Sửa 126 lỗi ở `dev_100`, chốt `dev_50_audited` vs. `test_50`, chứng minh **0% data leakage**.
4. **Slide 4 — Overall System Flow:** Sơ đồ 1 luồng: `Core (NL2FOL + Z3/Neuro-Symbolic)` $\rightarrow$ `Extension (Reasoning Trace & P3 Evaluator)`.
5. **Slide 5 — Core Results (P1 & P2):** Bảng & biểu đồ `dev100` (`76.0% / 67.08%`) và `test50` (`100% / 90.39%`).
6. **Slide 6 — Extension 1: Explanation Methods:** Sơ đồ đối chiếu nhanh `A, B, C, D` (+ ý tưởng bổ sung `Pre-Scaffolding`).
7. **Slide 7 — Extension 2: Black-Box P3 Evaluator:** Sơ đồ 2 trục `Logic_Score` (`Parser + Proof-DAG + Z3`) tách biệt `Pedagogical_Score` (`CheckEval` G1–G5).
8. **Slide 8 — Explanation Results & Cost Trade-off:** Bảng đối chiếu chất lượng P3 vs. `avg_llm_calls` & `avg_latency_sec` (`D` cân bằng tốt nhất).
9. **Slide 9 — Error Analysis (Case Study):** Ca điển hình (`T1_0022` vs `Atlas server`) chỉ rõ: `B` rỗng, `A/C` sai *ONLY IF*, `D` lệch pha `NL–FOL`.
10. **Slide 10 — Conclusion & Limitations:** Chốt 3 đóng góp chính, giới hạn và hướng phát triển.

---

## 4. Checklist Neo Quy trình Thực hiện Trước Khi Viết Báo cáo

- [ ] **P1 + P2 (`dev100` & `test50`):** Đã có số liệu chốt đầy đủ.
- [ ] **Kiểm tra `dev_50_audited.json`:** Chạy `fol_parser.py` + `z3_solver.py` xác nhận 100% `premises-FOL` hợp lệ.
- [ ] **Chạy lại `exp2` trên `dev_50` (bản đã vá `max_new_tokens=1024`):** Lấy số liệu sạch cho `A, B, C, D` (Oracle) + 1 lượt ghép `End-to-End` (từ `Neuro-Symbolic Proposed`). *(Bổ sung `Pre-Inference Z3 Scaffolding` nếu kịp).*
- [ ] **Chạy bộ chấm P3 (`Logic_Score` + `Pedagogical_Score`):** Chấm các file `.jsonl` trên `dev_50` (và kiểm thử nhiễu nếu kịp).
- [ ] **Xuất bảng & hình cuối cùng:** Chạy `src/reporting/make_tables_figures.py` $\rightarrow$ đưa vào Slide & Báo cáo ACL.
