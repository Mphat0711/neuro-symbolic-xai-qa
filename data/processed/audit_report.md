# Nhật ký Audit & Chuẩn hóa Dữ liệu (NL-to-FOL)

- **Nguồn dữ liệu gốc:** `data/Logic_Based_Educational_Queries.json` (411 records)
- **Quy ước FOL chuẩn (Option A - Unicode FOLIO/MALLS):** `∀x (...)`, `∃x (...)`, `¬`, `∧`, `∨`, `→`, `↔`, `⊕` + giữ toán tử so sánh/số học (`≥`, `≤`, `<`, `>`, `=`, `≠`, `+`, `-`, `*`, `/`).
- **Lỗi JSON gốc đã xử lý (in-memory, giữ nguyên file gốc):** Line 66: replaced '9,th' -> '9,'

## 1. Thống kê lỗi trên toàn bộ 411 records

| Loại vấn đề | Số records bị ảnh hưởng |
| :--- | ---: |
| `meta_implication` | 157 |
| `abbreviated_predicates` | 114 |
| `too_many_premises` | 83 |
| `unbound_vars` | 65 |
| `parse_errors` | 36 |
| `misaligned_nl_fol` | 11 |
| `non_fol_algebra` | 10 |
| `no_quantifiers` | 10 |
| `too_few_premises` | 10 |
| `nl_has_fol_symbols` | 9 |
| `cross_premise_anaphora` | 8 |
| `arity_mismatch` | 4 |
| `nl_has_vietnamese` | 4 |
| `missing_fol` | 2 |
| `semantic_negation_error` | 1 |

## 2. Kết quả chọn tập `dev_100` (100 records sạch & đa dạng 4 chiều)

- **Số records:** 100
- **Tổng số cặp `(NL, FOL)`:** 802
- **Tỷ lệ hợp lệ cú pháp (SVR) sau chuẩn hóa:** 802/802 (**100.00%**)
- **Đảm bảo chống rò rỉ dữ liệu (Zero Leakage):** Đã loại 8 record trùng/gần trùng (Jaccard ≥ 0.30) với `dev_100` khỏi `train_pool` (record IDs: [0, 2, 9, 16, 53, 183, 295, 395]).

### Chiều 1 — Số tiền đề / record (`premise_bin`)

| Nhóm số tiền đề | Số records |
| :--- | ---: |
| `short(4-7)` | 54 |
| `med(8-12)` | 41 |
| `long(13+)` | 5 |

### Chiều 2 — Tác vụ (`task_type`)

| Loại tác vụ | Số records |
| :--- | ---: |
| `MCQ+YN` (Trắc nghiệm + Yes/No/Uncertain) | 31 |
| `YN_only` (Yes/No/Uncertain) | 69 |

### Chiều 3 — Pattern / Cấu trúc FOL (`stratum`)

| Tầng cấu trúc (Pattern) | Số records | Mô tả |
| :--- | ---: | :--- |
| `math_comparison` | 8 | Chứa toán tử so sánh/số học (`≥`, `≤`, `<`, `>`, `=`, `≠`) |
| `multi_arity_nested` | 25 | Predicate đa ngôi `P(x, y)` và/hoặc lượng từ lồng nhau `∀x ∀y`, `∀x ∃y` |
| `ground_and_rules` | 17 | Kết hợp luật lượng từ (`∀`/`∃`) với sự kiện cụ thể (`P(Sophia)`) |
| `rich_connectives` | 8 | Phủ rộng các toán tử `∨`, `↔`, `¬`, `∧`, kết hợp cả `∀` và `∃` |
| `standard_fol` | 42 | Luật suy diễn lượng từ chuẩn với predicate mô tả rõ nghĩa |

### Chiều 4 — Độ dài câu NL trung bình (`length_bin`)

| Nhóm độ dài | Số records |
| :--- | ---: |
| `short(<11w)` | 36 |
| `med(11-15w)` | 54 |
| `long(>15w)` | 10 |

### Độ phủ đặc trưng logic trong `dev_100`

| Đặc trưng | Số records có mặt |
| :--- | ---: |
| `has_and` | 46 |
| `has_arith` | 1 |
| `has_cmp` | 8 |
| `has_exists` | 39 |
| `has_forall` | 100 |
| `has_ground` | 31 |
| `has_iff` | 2 |
| `has_implies` | 100 |
| `has_multi_arity` | 14 |
| `has_nested_quant` | 27 |
| `has_not` | 63 |
| `has_or` | 10 |

## 3. Tập `train_pool` còn lại (phục vụ bước làm sạch & tăng cường dữ liệu)

- **Tổng số records:** 303
- **Records sạch sẵn:** 2
- **Records cần làm sạch/sửa chữa trước khi train:** 301