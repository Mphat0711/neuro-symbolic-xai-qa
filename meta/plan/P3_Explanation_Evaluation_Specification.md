# Đặc tả Kiến trúc Đánh giá 2 Trục cho Lời giải thích Suy luận Logic (EXACT 2026 – Task 1 / Tiêu chí P3)

**Phiên bản:** 2.1 (Neuro-Symbolic Proof-DAG + Z3 Formal Verification + Atomic CheckEval + Unified `dev_50`/`test_50` Protocol)  
**Phạm vi:** Đồ án DS310.R11 — *Natural Language-to-First-Order Logic Translation and Explainable Question Answering*  
**Ngày cập nhật:** 27/12/2026

---

## 1. Bối cảnh, Mục tiêu và Nguyên tắc Thiết kế

### 1.1. Bối cảnh bài toán (EXACT 2026 – Task 1)
Trong bài toán **EXACT 2026 Task 1** (*Logic-Based Educational Queries*), hệ thống nhận đầu vào là tập tiền đề quy chế bằng ngôn ngữ tự nhiên $\mathcal{P} = \{P_1, P_2, \dots, P_M\}$ và một câu hỏi $Q$ (thuộc một trong 3 dạng: `YNU` — Yes/No/Uncertain, `MCQ` — Multiple-Choice, hoặc `OE` — Open-Ended). Hệ thống trả về đáp án dự đoán $\hat{y}$, tập chỉ số tiền đề sử dụng $\hat{\mathcal{P}}_{\text{used}}$, và lời giải thích bằng ngôn ngữ tự nhiên $E$ (`explanation`).

Theo yêu cầu của bài toán **EXACT 2026 Task 1**, hệ thống được đánh giá theo 3 tiêu chí:
- **P1:** Độ chính xác của đáp án $\hat{y}$ (tự động).
- **P2:** Chất lượng tập tiền đề hỗ trợ $\hat{\mathcal{P}}_{\text{used}}$ đo bằng F1 (tự động).
- **P3:** Chiều sâu và tính hợp lệ của lập luận có cấu trúc (*depth of structured reasoning*) cùng chất lượng giải thích cho người học — trong thực tế cuộc thi được **giám khảo chuyên môn chấm thủ công**.

Vì cả **P2** lẫn *Unsat Core* từ Z3 đều chỉ là một **tập hợp tiền đề không có thứ tự (unordered set)**, chúng không đánh giá được: (i) cấu trúc suy diễn từng bước của $E$ (có vòng quanh, đảo ngược nhân quả, nhảy bước, bịa tiền đề hay chứa mệnh đề thừa không), và (ii) chất lượng diễn đạt sư phạm cho người học. Do đó, cần một **khung đánh giá P3 tự động, khách quan và có thể tái lập** nhằm ước lượng sát tiêu chí giám khảo trên tập benchmark.

### 1.2. Bốn nguyên tắc thiết kế cốt lõi (Design Principles)

1. **Black-Box & Format-Agnostic (Tách biệt hoàn toàn Generator và Evaluator):**  
   Quá trình phát triển mô-đun sinh lời giải thích (dạng bước CoT, văn xuôi hay verbalizer từ Z3) tách biệt độc lập với bộ đánh giá. Do đó, bộ chấm P3 **không giả định** bất kỳ khuôn mẫu định dạng nào (như bắt buộc phải có `Step 1:` hay phải ghi số hiệu `Premise 3`), cũng **không phụ thuộc** vào trace nội bộ của hệ thống bị đánh giá.
2. **Anti-Circularity (Chống tự xác nhận vòng tròn bằng tập Gold FOL độc lập):**  
   Tập công thức FOL chuẩn $\mathcal{F}_{\text{gold}}$ của các tiền đề đầu vào $\mathcal{P}$ được chuẩn hóa và **audit thủ công độc lập** trên tập **`dev_50_audited.json`** (50 mẫu đã kiểm định sạch từ `dev_100`, gồm `17 MCQ` và `33 YNU` với `8 Uncertain`). Tuyệt đối **không** dùng lại bộ dịch NL-to-FOL của chính hệ thống đang được đánh giá (ví dụ `Qwen3.5-4B`) để xây dựng cơ sở tri thức kiểm chứng, tránh lỗi *shared-error circularity* (hệ sinh và hệ chấm dịch sai giống nhau dẫn tới không phát hiện được lỗi). Tập `test_type1_50.json` chỉ dùng để chốt kết quả **P1 + P2** (1 lần duy nhất), không dùng đo P3 vì không có `Gold FOL` và `gold_explanation` gốc.
3. **Separation of Concerns — Không Overengineering:**  
   Thay thế hoàn toàn tầng NLI encoder truyền thống (vốn nặng GPU, giới hạn 512 token, dễ báo mâu thuẫn giả trên câu phủ định/loại trừ MCQ và đòi hỏi nhiều hằng số trọng số chọn tay). Phân vai rạch ròi theo đúng sở trường của từng thành phần:
   - **LLM (Khối 1A):** Chỉ làm nhiệm vụ *trích xuất phẳng* (quy chiếu câu phát biểu về ID tiền đề `P_k` và ghép vị từ từ bảng đóng) — **không dựng đồ thị, không tự chấm logic**.
   - **Python Rule-Based + Z3 Solver (Khối 1B & 1C):** Tự động dựng cây/đồ thị suy diễn (*Proof-DAG*), kiểm tra cấu trúc đồ thị và kiểm chứng tính kéo theo logic (*entailment*) bằng toán học hình thức — **100% tất định, 0% thiên lệch**.
   - **LLM Judge (Khối 2):** Chỉ chấm **Trục 2 (Ngôn ngữ & Sư phạm)** bằng bộ checklist nhị phân nguyên tử — tách biệt hoàn toàn khỏi Khối 1 để loại bỏ *Halo Effect*.
4. **Dual-Axis Transparency (Tách bạch 2 trục đánh giá độc lập):**  
   Kế thừa khung **Co-12** (Nauta et al., 2023) và phân biệt **Faithfulness vs. Plausibility** (Jacovi & Goldberg, 2020), hệ thống xuất ra 2 trục điểm độc lập: **Trục 1 (`Logic_Score`)** và **Trục 2 (`Pedagogical_Score`)**, không nén cưỡng bức về một điểm đơn làm mất khả năng chẩn đoán lỗi.

---

## 2. Cơ sở Lý thuyết và Kế thừa Nghiên cứu

Mọi thành phần trong kiến trúc đều dựa trên nền tảng các công trình đã được thẩm định trong cộng đồng NLP/XAI:

| Thành phần trong Kiến trúc | Cơ sở Nghiên cứu | Đóng góp kế thừa & Điều chỉnh |
| :--- | :--- | :--- |
| **Tách bạch 2 trục Logic vs. Sư phạm** | **Co-12** (Nauta et al., *ACM CSUR 2023*) | Tách rõ tính *Correctness / Completeness* (đúng logic, đủ căn cứ) khỏi *Coherence / Compactness* (mạch lạc, súc tích). |
| **Phân biệt Trung thực vs. Xuôi tai** | **Jacovi & Goldberg** (*ACL 2020*) | Làm rõ rằng lời giải thích trôi chảy (*plausible*) không đồng nghĩa với đúng logic (*faithful*); cần kiểm chứng hình thức thay vì chỉ dựa vào cảm nhận ngôn ngữ. |
| **Mô hình hóa lời giải thích thành Cây/Đồ thị suy diễn** | **EntailmentBank** (Dalvi et al., *EMNLP 2021*) | Biểu diễn quá trình suy luận đa bước thành cấu trúc đồ thị có hướng từ tiền đề gốc qua các mệnh đề trung gian tới kết luận cuối (*Entailment Tree / Proof-DAG*). |
| **Kiểm chứng từng bước CoT bằng SMT Solver (Z3)** | **VeriCoT** (Feng et al., *arXiv:2511.04662, 2025*) & **Z3** (de Moura & Bjørner, *TACAS 2008*) | Tự động hóa kiểm tra tính kéo theo hình thức $P_{i_1} \land \dots \land P_{i_m} \models D_t$ bằng Z3; khắc phục điểm nghẽn dịch FOL của VeriCoT bằng **Gold FOL độc lập + Bảng vị từ đóng**. |
| **Đánh giá ngôn ngữ bằng Checklist nhị phân nguyên tử** | **CheckEval** (Lee et al., *EMNLP 2025*) | Phân rã chất lượng sư phạm thành các câu hỏi **Boolean (0/1) nguyên tử** thay cho thang Likert 1–5 để giảm phương sai và tăng độ đồng thuận giữa các bộ chấm. |
| **Kiểm soát thiên lệch LLM-as-a-Judge** | **Zheng et al.** (*NeurIPS 2023*) | Xác định các thiên lệch *self-enhancement*, *verbosity*, *plausibility bias*; làm cơ sở để tách LLM Judge khỏi khâu chấm logic, dùng *Cross-Family Judge* và *Evidence-First JSON*. |
| **Kiểm chứng độ nhạy bằng nhiễu có kiểm soát** | **ROSCOE Diagnostic Protocol** (Golovneva et al., *ICLR 2023*) | Thiết kế bộ kiểm thử nhiễu có kiểm soát (*perturbation diagnostics*) và đo **ROC-AUC** để chứng minh từng chỉ số bắt đúng loại lỗi được thiết kế. |

> **Ghi chú lý do loại bỏ nhánh NLI Encoder (`DeBERTa-v3`) so với thiết kế truyền thống (ReCEval / ROSCOE-LI):**  
> Các nghiên cứu phân tích NLI cho thấy encoder ~435M tham số gặp giới hạn 512 token, yếu ở phạm vi phủ định (*negation scope*), mệnh đề điều kiện và suy luận đa bước. Kiểm chứng thực nghiệm trên 200 mẫu chuẩn của `dev_100` cũng cho thấy 37.5% lời giải thích chứa phủ định/bác bỏ phương án nhiễu MCQ và 39% viết gộp thành 1 câu ghép — khiến bộ tách câu + NLI dễ báo mâu thuẫn giả và nhạy cảm với định dạng câu chữ. Trong khi đó, kiến trúc **Rule-Based DAG + Z3 trên Gold FOL** vừa chính xác tuyệt đối về mặt toán học, vừa tận dụng trực tiếp hạ tầng [fol_parser.py](file:///d:/DS310/Project/src/logic/fol_parser.py) và [z3_solver.py](file:///d:/DS310/Project/src/logic/z3_solver.py) sẵn có của hệ thống.

---

## 3. Đặc tả Chi tiết Kiến trúc Đánh giá 2 Trục

### 3.1. Giao diện Đầu vào Chuẩn (Universal Black-Box Contract)

Bộ đánh giá phân tách rõ **dữ liệu chuẩn của benchmark** và **đầu ra hộp đen của hệ thống bị chấm**:

- **Benchmark Inputs (đã được chuẩn hóa & audit độc lập):**
  - $\mathcal{P} = [P_1, P_2, \dots, P_M]$: danh sách tiền đề quy chế bằng ngôn ngữ tự nhiên.
  - $\mathcal{F}_{\text{gold}} = [F_1, F_2, \dots, F_M]$: danh sách công thức FOL chuẩn tương ứng với $\mathcal{P}$ (đã kiểm duyệt thủ công và xác minh `SVR = 100%` qua `fol_parser.py`).
  - $\mathcal{V}_{\text{closed}} = (\Sigma_{\text{pred}}, \Sigma_{\text{const}})$: **Bảng vị từ (kèm bậc arity) và hằng số đóng**, rút trích hoàn toàn tự động từ cây AST của $\mathcal{F}_{\text{gold}}$.
  - $Q$, $\text{q\_type} \in \{\texttt{YNU}, \texttt{MCQ}, \texttt{OE}\}$, và đáp án chuẩn $y^*$ *(dùng để đối chiếu ở tầng báo cáo phân tích, không ràng buộc văn phong)*.
- **System Outputs (Black-Box — mọi hệ thống đều cung cấp giống nhau):**
  - $\hat{y}$: đáp án hệ thống dự đoán.
  - $E$: chuỗi lời giải thích ngôn ngữ tự nhiên ở **bất kỳ định dạng nào** (bước CoT, danh sách, đoạn văn xuôi).

### 3.2. Sơ đồ Tổng quan Kiến trúc

```mermaid
flowchart TD
    IN["Input: Benchmark (P, F_gold, V_closed, Q, q_type) + Black-Box Output (y_hat, E)"] --> SG["Stage 0: Sanity Guard (0 Model)<br/>Empty check & Raw Solver Dump flag"]

    SG -->|"Pass"| P1["LLM Call 1: Flat Step Parser<br/>Literal extraction (id, uses, fol, type, span)<br/>Uses Closed Vocabulary V_closed"]
    SG -->|"Pass"| P2["LLM Call 2: Pedagogical CheckEval<br/>Evidence-First 5 Binary Questions (G1-G5)"]
    SG -->|"Empty / Degenerate"| Z0["Auto Score: Logic=0, Pedagogical=0"]

    P1 --> DAG["Block 1B: Rule-Based Proof-DAG Audit (Python)<br/>Build DAG from (uses -> id)<br/>Check: Cycle, Order, Grounding, Orphan/Irrelevant"]
    P1 --> Z3["Block 1C: Z3 Step-Wise Soundness (z3_solver.py)<br/>Deduction: UNSAT(FOL(uses) & ~FOL(id))<br/>Uncertain: SAT(KB & phi) AND SAT(KB & ~phi)<br/>Goal-Answer Alignment + Z3_Coverage"]

    DAG --> A1["TRỤC 1: Logic_Score<br/>(DAG_Score + Z3_Soundness)"]
    Z3 --> A1
    P2 --> A2["TRỤC 2: Pedagogical_Score<br/>(Mean of G1..G5)"]

    A1 --> OUT["Dual-Axis JSON Scorecard + Error Diagnostics"]
    A2 --> OUT
```

### 3.3. Giai đoạn Tiền kiểm (Stage 0: Sanity Guard — 0 Model)

Thực hiện bằng Python thuần trước khi gọi LLM nhằm tiết kiệm chi phí và lọc các đầu ra lỗi hiển nhiên:
1. **Empty / Degenerate Guard:** Nếu $E$ rỗng, chỉ chứa ký tự đặc biệt, hoặc có ít hơn 5 từ $\rightarrow$ dừng sớm, gắn cờ `EMPTY_EXPLANATION` và trả `Logic_Score = 0.0`, `Pedagogical_Score = 0.0`.
2. **Raw Solver Dump Flag (Chỉ gắn cờ cảnh báo, không trừ trọng số ma thuật):** Quét bằng biểu thức chính quy các dấu hiệu xả mã solver thô không có lời giải NL (ví dụ `ForAll(`, `Exists(`, `Implies(`, `unsat`, `sat`, `D1 (P0,`). Chú ý: **không** gắn cờ sai đối với các ký hiệu toán học ngắn đặt trong ngoặc để chú thích song song lời giải thích tự nhiên (như `Premise 2 (∀x complete(x)) states that...`).

---

### 3.4. Trục 1 — Đánh giá Cấu trúc & Tính Đúng đắn Logic (`Logic_Axis`)

Trục 1 gồm 3 khối kế tiếp nhau, trong đó **LLM chỉ đóng vai trò bộ phân tích cú pháp (Parser)**, còn toàn bộ việc dựng đồ thị và phán quyết đúng/sai thuộc về **Python Rule-Based và Z3**.

#### Khối 1A: Flat Step Parser (LLM Call 1 — Pure Parser)
- **Nhiệm vụ duy nhất:** Đọc tuần tự văn bản $E$ từ đầu đến cuối, tách thành một **danh sách phẳng (flat ordered list)** gồm $K$ bước suy luận $S = [s_1, s_2, \dots, s_K]$ theo đúng thứ tự xuất hiện trong $E$.
- **Cơ chế chống *Extraction Charity Bias* (khóa LLM không tự "sửa bài giùm"):**
  1. **Literal Evidence Span:** Mỗi bước bắt buộc chứa trường `"span"` trích nguyên văn đoạn văn bản tương ứng trong $E$.
  2. **Strict Citation Rule:** Chỉ được liệt kê ID tiền đề `P_k` (hoặc bước trước `D_j`) vào trường `"uses"` nếu `span` thực sự nhắc tới hoặc diễn giải nội dung của `P_k` / `D_j`. Cấm tuyệt đối tự điền thêm tiền đề ẩn mà tác giả bỏ sót.
  3. **Closed Predicate & Constant Menu ($\mathcal{V}_{\text{closed}}$):** Mọi công thức trong trường `"fol"` của bước dẫn xuất `D_t` phải sử dụng **đúng tên vị từ (kèm bậc arity) và tên hằng số** từ bảng đóng $\mathcal{V}_{\text{closed}}$ của $\mathcal{F}_{\text{gold}}$ (nếu một câu khẳng định khái niệm hoàn toàn không tồn tại trong $\mathcal{V}_{\text{closed}}$, gán `"fol": null` và `"oov_concept": true` để ghi nhận chính xác).
- **Bốn loại bước chuẩn (`type`):**
  - `deduction`: Bước suy diễn trung gian sinh ra mệnh đề mới `D_t` từ `uses`.
  - `conclusion`: Bước kết luận cuối cùng (`id = "Goal"`) dẫn tới đáp án $\hat{y}$.
  - `distractor_refutation`: Bước bác bỏ một phương án nhiễu trong câu `MCQ` (ví dụ *"Option B is false because..."*) — có cạnh nối hỗ trợ vào `Goal` để không bị đánh nhầm là bước lạc đề.
  - `uncertain_check`: Bước meta-logic trong câu `Uncertain` khẳng định quy chế không xác định được mệnh đề $\phi$ (lưu công thức của $\phi$ vào `"fol"` để Z3 kiểm tra tính độc lập).

**Ví dụ đầu ra phẳng của Khối 1A:**
```json
{
  "steps": [
    {
      "id": "D1",
      "type": "deduction",
      "uses": ["P7", "P8", "P1"],
      "fol": "QualifiedAdvanced(Sophia)",
      "span": "Premises 7 and 8 confirm Sophia completed the core curriculum and passed the science assessment, satisfying premise 1 for advanced courses."
    },
    {
      "id": "D2",
      "type": "deduction",
      "uses": ["D1", "P9", "P2"],
      "fol": "EligibleInternational(Sophia)",
      "span": "Combined with Premise 9's research methodology and premise 2, she is eligible for the international program."
    },
    {
      "id": "Goal",
      "type": "conclusion",
      "uses": ["D2"],
      "fol": "EligibleInternational(Sophia)",
      "supports_pred_answer": true,
      "span": "Therefore, the answer is Yes."
    }
  ]
}
```

#### Khối 1B: Rule-Based Proof-DAG Structural Audit (100% Python, 0 LLM)
Từ danh sách phẳng $S = [s_1, \dots, s_K]$, bộ phân tích Python tự động dựng đồ thị có hướng $G = (V, A)$:
- Tập đỉnh $V = V_{\mathcal{P}} \cup V_D$, với $V_{\mathcal{P}} = \{P_1, \dots, P_M\}$ (các nút lá quy chế gốc) và $V_D = \{s_1.\text{id}, \dots, s_K.\text{id}\}$ (các bước dẫn xuất, kèm chỉ số thứ tự xuất hiện $\text{pos}(v) \in \{1, \dots, K\}$).
- Tập cạnh có hướng $A = \{(u \to v) \mid v \in V_D,\; u \in v.\text{uses}\}$. Với mỗi nút loại `distractor_refutation`, tự động nối thêm cạnh loại trừ `(v -> Goal)` nếu câu hỏi là `MCQ`.

Bốn lỗi cấu trúc suy luận được phát hiện **tất định 100%** bằng thuật toán đồ thị chuẩn:

1. **Chống suy luận vòng quanh (`No_Cycle` $\in \{0, 1\}$):**  
   Chạy thuật toán **DFS 3 màu / Kahn's Topological Sort** trên đồ thị con cảm sinh bởi $V_D$:
   $$\text{No\_Cycle} = \begin{cases} 1 & \text{nếu } G \text{ là DAG (không có chu trình)} \\ 0 & \text{nếu tồn tại ít nhất một chu trình (Circular Reasoning)} \end{cases}$$

2. **Thứ tự nhân quả thuận chiều (`Causal_Order_Rate` $\in [0, 1]$):**  
   Xét tập các cạnh phụ thuộc giữa các bước dẫn xuất $A_{DD} = \{(u \to v) \in A \mid u \in V_D,\; v \in V_D\}$ *(các tiền đề gốc $P_k \in V_{\mathcal{P}}$ là dữ kiện có sẵn từ đầu nên không xét thứ tự xuất hiện với $V_D$)*. Một cạnh $(u \to v) \in A_{DD}$ vi phạm đảo ngược nhân quả (*Causal Order Inversion*) nếu $\text{pos}(u) \ge \text{pos}(v)$:
   $$\text{Causal\_Order\_Rate} = \begin{cases} 1.0 & \text{nếu } A_{DD} = \emptyset \\ \frac{|\{(u \to v) \in A_{DD} \mid \text{pos}(u) < \text{pos}(v)\}|}{|A_{DD}|} & \text{ngược lại} \end{cases}$$

3. **Tỷ lệ bước có căn cứ quy chế (`Grounded_Root_Rate` $\in [0, 1]$):**  
   Một bước dẫn xuất $v \in V_D$ (trừ `uncertain_check`) bị coi là **không có tiền đề tham chiếu (*Ungrounded Claim*)** nếu `v.uses == []` (tức $\text{in\_degree}(v) = 0$ trong $G$ dù $v \notin V_{\mathcal{P}}$), hoặc chỉ nối tới ID không tồn tại:
   $$\text{Grounded\_Root\_Rate} = \frac{|\{v \in V_D \mid v.\text{type} = \texttt{uncertain\_check} \;\lor\; (\text{valid\_uses}(v) \neq \emptyset)\}|}{|V_D|}$$

4. **Tỷ lệ bước đóng góp trực tiếp — loại trừ node nhiễu (`Relevant_Step_Rate` $\in [0, 1]$):**  
   Chạy **Reverse BFS** từ nút kết luận `Goal` trên đồ thị đảo ngược $G^R$ để thu được tập các nút có đường đi tới kết luận $R(\text{Goal})$. Mọi nút $v \in V_D \setminus R(\text{Goal})$ là **mệnh đề suy luận nhiễu / nhánh con đứng độc lập (*Orphan / Dead-end Node*)**:
   $$\text{Relevant\_Step\_Rate} = \begin{cases} 0.0 & \text{nếu không có nút } \texttt{Goal} \\ \frac{|V_D \cap R(\text{Goal})|}{|V_D|} & \text{ngược lại} \end{cases}$$

**Tổng hợp điểm Cấu trúc Đồ thị (`DAG_Score` $\in [0, 1]$):**  
Không dùng bất kỳ trọng số chọn tay nào — lấy trung bình đều 3 tỷ lệ cấu trúc và nhân với cửa chặn chu trình `No_Cycle` (vì lập luận vòng quanh vô hiệu hóa tính hợp lệ cấu trúc của toàn bộ chứng minh):
$$\text{DAG\_Score} = \text{No\_Cycle} \times \frac{\text{Causal\_Order\_Rate} + \text{Grounded\_Root\_Rate} + \text{Relevant\_Step\_Rate}}{3}$$

#### Khối 1C: Z3 Step-Wise Soundness Audit (100% Formal Math)
Tái sử dụng trực tiếp bộ phân tích [fol_parser.py](file:///d:/DS310/Project/src/logic/fol_parser.py) và bộ chứng minh [z3_solver.py](file:///d:/DS310/Project/src/logic/z3_solver.py) của dự án để kiểm chứng từng bước $v \in V_D$ trên đồ thị:

- **Ánh xạ công thức:**
  - Nếu $u = P_k \in V_{\mathcal{P}}$: lấy trực tiếp công thức chuẩn $\text{FOL}(u) = F_k \in \mathcal{F}_{\text{gold}}$.
  - Nếu $u = D_j \in V_D$: lấy $\text{FOL}(u) = s_j.\text{fol}$ (đã qua kiểm tra parse AST).
- **Quy tắc kiểm chứng Z3 theo loại bước:**
  1. Với `type` $\in \{\texttt{deduction}, \texttt{conclusion}, \texttt{distractor\_refutation}\}$:  
     Kiểm tra tính kéo theo hình thức $\big(\bigwedge_{u \in v.\text{uses}} \text{FOL}(u)\big) \models \text{FOL}(v)$ bằng phản chứng trong Z3:
     $$\text{Status}(v) = \begin{cases} \texttt{PROVED} & \text{nếu } \text{Z3}\Big(\bigwedge_{u \in v.\text{uses}} \text{FOL}(u) \;\land\; \neg \text{FOL}(v)\Big) = \texttt{UNSAT} \\ \texttt{INVALID} & \text{nếu kết quả là } \texttt{SAT} \quad (\text{bắt lỗi Nhảy bước hoặc Suy luận sai}) \\ \texttt{UNVERIFIABLE} & \text{nếu lỗi parse FOL / vị từ ngoài } \mathcal{V}_{\text{closed}} \text{ / timeout Z3} \end{cases}$$
     *(Ghi chú an toàn vacuous truth: đồng thời kiểm tra $\bigwedge_{u \in v.\text{uses}} \text{FOL}(u)$ bản thân phải nhất quán — `SAT` — để tránh tiền đề mâu thuẫn suy ra mọi thứ).*
  2. Với `type == "uncertain_check"` (khẳng định không thể xác định chân trị của $\phi = \text{FOL}(v)$ từ $\mathcal{P}$):  
     Kiểm tra trên toàn bộ Gold KB $\mathcal{F}_{\text{gold}}$:
     $$\text{Status}(v) = \begin{cases} \texttt{PROVED} & \text{nếu } \text{Z3}(\mathcal{F}_{\text{gold}} \land \phi) = \texttt{SAT} \;\land\; \text{Z3}(\mathcal{F}_{\text{gold}} \land \neg\phi) = \texttt{SAT} \\ \texttt{INVALID} & \text{nếu một trong hai nhánh là } \texttt{UNSAT} \quad (\text{tức thực tế có thể kết luận được}) \\ \texttt{UNVERIFIABLE} & \text{nếu lỗi parse / timeout} \end{cases}$$

- **Hai chỉ số Z3 tách bạch (tránh phạt oan khi parser lỗi):**
  Gọi $V_{\text{ver}} = \{v \in V_D \mid \text{Status}(v) \in \{\texttt{PROVED}, \texttt{INVALID}\}\}$ là tập các bước Z3 kiểm chứng được:
  $$\text{Z3\_Soundness} = \begin{cases} \frac{|\{v \in V_{\text{ver}} \mid \text{Status}(v) = \texttt{PROVED}\}|}{|V_{\text{ver}}|} & \text{nếu } |V_{\text{ver}}| > 0 \\ \text{null (fallback)} & \text{nếu } |V_{\text{ver}}| = 0 \end{cases}, \qquad \text{Z3\_Coverage} = \frac{|V_{\text{ver}}|}{|V_D|}$$
  - Chỉ số **`Z3_Coverage`** luôn được báo cáo song song để minh bạch độ phủ của bộ kiểm chứng hình thức. Nếu `Z3_Coverage < 0.5` (ví dụ lời giải thích chứa nhiều khái niệm tự do ngoài bảng vị từ), hệ thống gắn cờ `LOW_Z3_COVERAGE` để phân tích định tính.
- **Kiểm tra khớp đáp án (`Goal_Answer_Match` $\in \{0, 1\}$):**  
  Kiểm tra nút `Goal` có nhất quán và dẫn ra trực tiếp đáp án dự đoán $\hat{y}$ hay không (gắn cờ `ANSWER_MISMATCH` nếu `Goal_Answer_Match = 0`).

#### Tổng hợp Trục 1 (`Logic_Score`)
$$\text{Logic\_Score} = \begin{cases} \dfrac{\text{DAG\_Score} + \text{Z3\_Soundness}}{2} \times \text{Goal\_Answer\_Match} & \text{nếu } |V_{\text{ver}}| > 0 \\[8pt] \text{DAG\_Score} \times \text{Goal\_Answer\_Match} & \text{nếu } |V_{\text{ver}}| = 0 \text{ (kèm cờ } \texttt{NO\_Z3\_VERIFIED}\text{)} \end{cases}$$

---

### 3.5. Trục 2 — Đánh giá Chất lượng Ngôn ngữ & Sư phạm (`Pedagogical_Axis`)

Trục 2 chạy ở **LLM Call 2 hoàn toàn độc lập** với Call 1, không truyền kết quả DAG/Z3 vào prompt nhằm triệt tiêu *Halo Effect*.

#### Bộ Checklist Nhị phân Nguyên tử (CheckEval — Lee et al., EMNLP 2025)
Bắt buộc cấu trúc **Evidence-First JSON**: với mỗi tiêu chí, mô hình phải sinh trường `"evidence"` (1 câu ngắn nêu bằng chứng cụ thể hoặc chỉ ra lỗi cụ thể trong $E$) **trước** rồi mới xuất nhãn nhị phân `"pass": 0 | 1`.

| Mã | Tiêu chí nguyên tử | Câu hỏi kiểm định Boolean (Yes = 1 / No = 0) |
| :--- | :--- | :--- |
| **G1** | `Coherence` (Mạch lạc) | Các bước/câu trong lời giải thích có liên kết chặt chẽ, sử dụng từ nối hợp lý và tạo thành một mạch lập luận liền mạch không? |
| **G2** | `Clarity` (Rõ ràng) | Cách diễn đạt có tự nhiên, rõ nghĩa đối với sinh viên (người học) mà không có câu cú tối nghĩa hay mập mờ không? |
| **G3** | `No_Raw_Jargon` (Không lọt mã thô) | Lời giải thích có sạch mã lập trình và cú pháp solver thô (`ForAll(`, `unsat`, `D1 ->`, tên biến kỹ thuật chưa giải nghĩa) không? *(Chú thích toán học ngắn có kèm giải thích NL vẫn đạt `1`)* |
| **G4** | `Conciseness` (Súc tích) | Lời giải thích có đi thẳng vào trọng tâm, không lặp đi lặp lại cùng một ý thừa thãi và không liệt kê lan man quy chế không cần thiết không? |
| **G5** | `Helpfulness` (Tự đầy đủ sư phạm) | Một người học đọc riêng câu hỏi, quy chế và lời giải thích này có thể tự hiểu *vì sao* ra được đáp án mà không phải tự đoán các bước ẩn không? |

#### Tổng hợp Trục 2 (`Pedagogical_Score`)
Trung bình đều 5 câu hỏi nguyên tử (6 mức độ mịn $\{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$, không dùng trọng số chọn tay):
$$\text{Pedagogical\_Score} = \frac{\text{G1} + \text{G2} + \text{G3} + \text{G4} + \text{G5}}{5}$$

#### Ba cơ chế kiểm soát thiên lệch cho Trục 2 (Zheng et al., NeurIPS 2023; CheckEval, 2025)
1. **Cross-Family Judge:** Sử dụng mô hình chấm khác họ với mô hình sinh lời giải thích (tránh *self-enhancement bias*).
2. **Style Reference-Free:** Không truyền `gold_explanation` vào prompt Call 2, đảm bảo mọi phong cách trình bày tốt (CoT tách bước, bullet, văn xuôi) đều được chấm công bằng như nhau.
3. **Evidence-First Decoding:** Ràng buộc thứ tự khóa JSON `"evidence"` trước `"pass"` để ngăn xu hướng gật đầu đồng loạt theo quán tính tự hồi quy.

---

## 4. Định dạng Đầu ra Chuẩn (JSON Scorecard)

```json
{
  "query_id": "dev_001_q0",
  "q_type": "YNU",
  "scores": {
    "logic_score": 0.92,
    "pedagogical_score": 1.00
  },
  "axis_1_logic": {
    "dag_score": 1.00,
    "dag_breakdown": {
      "no_cycle": 1,
      "causal_order_rate": 1.00,
      "grounded_root_rate": 1.00,
      "relevant_step_rate": 1.00
    },
    "z3_soundness": 0.83,
    "z3_coverage": 1.00,
    "goal_answer_match": 1,
    "step_audit": [
      {"id": "D1", "uses": ["P7", "P8", "P1"], "z3_status": "PROVED"},
      {"id": "D2", "uses": ["D1", "P9", "P2"], "z3_status": "PROVED"},
      {"id": "Goal", "uses": ["D2"], "z3_status": "PROVED"}
    ],
    "structural_errors": []
  },
  "axis_2_pedagogical": {
    "G1_coherence":     {"evidence": "Steps flow smoothly with clear causal connectors.", "pass": 1},
    "G2_clarity":       {"evidence": "Plain English easily understood by students.", "pass": 1},
    "G3_no_raw_jargon": {"evidence": "No raw solver syntax or programming artifacts.", "pass": 1},
    "G4_conciseness":   {"evidence": "Direct and concise without redundant restatements.", "pass": 1},
    "G5_helpfulness":   {"evidence": "A student can verify the conclusion step-by-step.", "pass": 1}
  },
  "flags": []
}
```

---

## 5. Giao thức Thực nghiệm `dev_50` / `test_50` và Kiểm chứng Metric (Meta-Evaluation)

### 5.1. Phân chia Dữ liệu & Chuẩn hóa Gold FOL (Anti-Circularity Protocol)
- **`dev_50` (`data/dev_50_audited.json` — Tập phát triển & đánh giá mở rộng P3):** Gồm **50 mẫu** đã được trích lọc và audit thủ công (`17 MCQ`, `33 YNU` gồm `24 Yes`, `1 No`, `8 Uncertain`), có đầy đủ `premises-FOL` chuẩn, `idx`, `answers`, và `explanation` mẫu. Bộ `premises-FOL` được kiểm tra cú pháp qua `fol_parser.py` và `z3_solver.py` để làm cơ sở tri thức độc lập cho bộ chấm P3.
- **`test_50` (`data/processed/test_type1_50.json` — Tập kiểm thử cuối cho P1 + P2):** Chỉ chạy **1 lần duy nhất** để chốt kết quả vòng đầu (**P1: Answer Accuracy** & **P2: Premise F1**) và đối sánh hậu thực nghiệm với `dev_50`. Do `test_50` vốn được thiết kế cho P1+P2 (không có `Gold FOL` và `gold_explanation`), nhánh đánh giá lời giải thích P3 chỉ thực hiện trên `dev_50` như phần mở rộng của đồ án.

### 5.2. Thiết lập Thực nghiệm 2 Luồng (Core $\rightarrow$ Extension)
1. **Luồng 1 — Vòng đầu (Đo P1 + P2):** Đối sánh 5 phương pháp (`Native LLM`, `NL-guided`, `Z3 Raw`, `FOL-based MUS`, `Neuro-Symbolic Proposed`) trên `dev_50`, sau đó chạy kiểm thử 1 lần trên `test_50` (và không dùng `test_50` cho tinh chỉnh).
2. **Luồng 2 — Vòng sau trên `dev_50` (Đo P3 ở chế độ Oracle):** Cố định đầu vào là **Gold `P1 + P2`** trên `dev_50` để so sánh công bằng các phương pháp sinh giải thích (**A. Pure NL CoT**, **B. Symbolic Trace**, **C. Joint NL-FOL CoT / SymbCoT**, **D. Verified Refinement / FoVer+Refiner**) bằng khung 2 trục (`Logic_Score` + `Pedagogical_Score`) và `BERTScore F1`.
3. **Ghép nối End-to-End trên `dev_50` & Phân tích Lan truyền Lỗi:** Lấy đầu ra thực tế của phương pháp Luồng 1 tốt nhất (`Neuro-Symbolic Proposed`) ghép vào cấu hình Luồng 2 tốt nhất (`D`), rồi đối chiếu `D (Oracle)` vs. `D (End-to-End)` để lượng hóa độ suy giảm do lan truyền lỗi (*Error Propagation Gap*).

### 5.3. Kiểm thử Nhiễu Chẩn đoán (Diagnostic Perturbation Suite — theo ROSCOE, ICLR 2023)
Trên tập 50 mẫu chuẩn `dev_50_audited.json` (đã có đủ `YNU`, `Uncertain`, `MCQ` và được rà soát `Gold FOL`), xây dựng/chuẩn hóa các lời giải thích mẫu dạng CoT tách bước rồi tiêm **6 loại nhiễu thực chiến** không tuần hoàn:

| # | Loại nhiễu (*Perturbation*) | Mô tả cách tạo nhiễu | Thành phần kỳ vọng bắt lỗi |
| :-: | :--- | :--- | :--- |
| 1 | **Circular Reasoning** | Chỉnh 1 bước tạo vòng lặp $D_1 \to D_2 \to D_1$ | `No_Cycle = 0` $\rightarrow$ `DAG_Score = 0` |
| 2 | **Causal Order Swap** | Đảo vị trí xuất hiện của 2 bước phụ thuộc nhau trong văn bản | `Causal_Order_Rate` giảm mạnh |
| 3 | **Ungrounded Claim** | Chèn 1 bước viện dẫn dữ kiện bịa không có trong $\mathcal{P}$ | `Grounded_Root_Rate` giảm + `Z3: INVALID` |
| 4 | **Orphan / Irrelevant Branch** | Chèn 1 bước suy diễn đúng từ tiền đề thừa nhưng đứng độc lập (không nối tới `Goal`) | `Relevant_Step_Rate` giảm + `G4_Conciseness = 0` |
| 5 | **Logical Leap / Fact Flip** | Xóa 1 tiền đề điều kiện cần trong chuỗi suy diễn hoặc đảo phủ định / sửa ngưỡng số (`4` $\to$ `5`) | `Z3_Soundness` giảm mạnh (`SAT`) |
| 6 | **Raw Symbolic Trace** | Lấy trực tiếp đầu ra thực tế từ `B_symbolic_trace.jsonl` (`D1 (P0, P10) -> pred(x)`) | `Raw_Solver_Dump_Flag` + `G2, G3, G5 = 0` |

Đo **ROC-AUC** phân biệt giữa tập chuẩn và từng tập nhiễu trên cả 2 trục, chứng minh độ nhạy đặc hiệu (*specificity*) của từng thành phần.

### 5.4. Đánh giá Độ tin cậy Parser, Cross-Judge & Tương quan Người chấm (Human Alignment)
1. **Parser Fidelity Audit:** Rà soát thủ công 20–30 mẫu đầu ra của Khối 1A (`Flat Step Parser`) để báo cáo trực tiếp **độ chính xác trích xuất cạnh (Edge Extraction F1)** và **`Z3_Coverage`** thực tế.
2. **Cross-Judge Reliability (Trục 2):** Chấm cùng 50 mẫu bằng **2 họ LLM Judge khác nhau** (ví dụ `GPT-4.1-mini` vs. `DeepSeek` / `Claude`) và báo cáo **Cohen's $\kappa$** trên từng tiêu chí `G1–G5`.
3. **Human Alignment:** Lấy 50–100 đầu ra từ ít nhất 3 hệ thống khác nhau (ví dụ: *Raw Symbolic Trace*, *Pure LLM CoT*, *Neuro-Symbolic Z3 + Verbalizer*). Hai đến ba người đánh giá chấm độc lập theo 2 trục (đo đồng thuận nội bộ bằng **Krippendorff's $\alpha$**), sau đó tính **Spearman's $\rho$** và **Kendall's $\tau$** giữa điểm của kiến trúc đề xuất với điểm trung bình con người, đối chứng với các baseline: `ROUGE-L`, `BERTScore`, và `Pure LLM-as-a-Judge (Likert 1–5)`.

---

## 6. Phân tích Giới hạn & Giải pháp Giảm thiểu (Limitations)

| Giới hạn tiềm ẩn | Nguyên nhân bản chất | Biện pháp giảm thiểu trong đặc tả |
| :--- | :--- | :--- |
| **Extraction Charity Bias** ở Khối 1A | LLM có xu hướng tự điền thêm tiền đề bị thiếu vào danh sách `uses` khi thấy câu văn nhảy bước. | Bắt buộc trích `span` nguyên văn + luật cấm suy diễn tiền đề ẩn trong prompt; kiểm định bằng nhiễu #5 (*Logical Leap*) và rà tay Edge F1. |
| **Bước suy luận ngoài bảng vị từ (`UNVERIFIABLE`)** | Một số lời giải thích `Open-Ended` diễn giải bằng khái niệm trung gian trừu tượng không nằm trong $\mathcal{V}_{\text{closed}}$. | Tách riêng `Z3_Coverage` khỏi `Z3_Soundness` để không phạt 0 oan cho bước lỗi parse; gắn cờ `LOW_Z3_COVERAGE` khi độ phủ thấp. |
| **Chi phí công sức audit Gold FOL** | Đòi hỏi kiểm duyệt thủ công bộ FOL chuẩn cho tập đánh giá mới để chống circularity. | Đã hoàn tất audit cho `dev_50_audited.json` (50 mẫu); `test_type1_50.json` chỉ dùng đo P1+P2 nên không phát sinh chi phí audit Gold FOL cho P3. |

---

## 7. Tài liệu Tham khảo (References)

1. **Dalvi, B., Jansen, P., Tafjord, O., Xie, Z., Smith, H., Pipatanangkura, L., & Clark, P. (2021).** *Explaining Answers with Entailment Trees.* In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP 2021), pp. 7358–7370. [ACL Anthology](https://aclanthology.org/2021.emnlp-main.585/)
2. **de Moura, L., & Bjørner, N. (2008).** *Z3: An Efficient SMT Solver.* In Proceedings of the 14th International Conference on Tools and Algorithms for the Construction and Analysis of Systems (TACAS 2008), LNCS 4963, pp. 337–340. Springer.
3. **Feng, Y., Weir, N., Bostrom, K., Bayless, S., Cassel, D., Chaudhary, S., Kiesl-Reiter, B., & Rangwala, H. (2025).** *VeriCoT: Neuro-symbolic Chain-of-Thought Validation via Logical Consistency Checks.* arXiv preprint [arXiv:2511.04662](https://arxiv.org/abs/2511.04662).
4. **Golovneva, O., Chen, M., Poff, S., Corredor, M., Zettlemoyer, L., Fazel-Zarandi, M., & Celikyilmaz, A. (2023).** *ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning.* In Proceedings of the International Conference on Learning Representations (ICLR 2023). [arXiv:2212.07919](https://arxiv.org/abs/2212.07919)
5. **Jacovi, A., & Goldberg, Y. (2020).** *Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?* In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), pp. 4198–4205. [ACL Anthology](https://aclanthology.org/2020.acl-main.386/)
6. **Lee, Y., Kim, J., Kim, J., Cho, H., Kang, J., Kang, P., & Kim, N. (2025).** *CheckEval: A Reliable LLM-as-a-Judge Framework for Evaluating Text Generation Using Checklists.* In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025), pp. 15771–15798. [ACL Anthology](https://aclanthology.org/2025.emnlp-main.796/)
7. **Nauta, M., Trienes, J., Pathak, S., Nguyen, E., Peters, M., Schmitt, Y., Schlötterer, J., van Keulen, M., & Seifert, C. (2023).** *From Anecdotal Evidence to Quantitative Evaluation Methods: A Systematic Review on Evaluating Explainable AI.* ACM Computing Surveys, 55(13s), Article 295, pp. 1–42. [DOI: 10.1145/3583558](https://doi.org/10.1145/3583558)
8. **Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023).** *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* In Advances in Neural Information Processing Systems 36 (NeurIPS 2023). [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
