# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Mạnh Hùng · **MSSV:** 2A202603496 · **Provider / model:** `LLM_PROVIDER=openai` (OpenRouter), `MODEL_STRONG=anthropic/claude-haiku-5-5`, `MODEL_FAST=anthropic/claude-haiku-5-5` (giá \$0.10 / $0.50 per 1M tokens)

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?

* Công bằng: Tất cả 6 hệ thống đều gọi chung hàm chat() trong kb/llm.py — cùng client, cùng model (MODEL_STRONG / MODEL_FAST), cùng max_tokens, và ngay cả khi hit cache (llm_cache.jsonl) hệ thống vẫn cộng lại tokens và seconds gốc đã ghi nhận. Thứ duy nhất thay đổi giữa các hệ thống là ngữ cảnh (context) đưa vào prompt.

* Cộng token đa luồng: Mỗi thread có một bộ đếm Usage riêng qua \_local = threading.local(). Trong pmap() (dùng ThreadPoolExecutor), mỗi worker gọi reset_usage() trước khi chạy, chạy xong thì lấy child = reset_usage() rồi dùng \_lock (threading.Lock()) gọi \_merge(parent, child) để gộp an toàn vào bộ đếm Usage của thread cha (caller).

2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?

* Các trường metadata trong YAML header: url, title, section, prev, next, links, symbols (khi đọc vào bằng read_page() còn có thêm slug từ tên file và markdown là nội dung trang).

* Chỗ dùng:

  * links (và prev/next): dùng ở Part 3 (follow_links trong kb/agentic_rag.py để agent nhảy sang trang liên kết) và Part 5 (deterministic_layer trong kb/graph_build.py tạo cạnh LINKS_TO và NEXT).

  * symbols: các API anchor mà trang trỏ tới (ví dụ Chart.load), dùng ở Part 5 (deterministic_layer) để tạo node sym: và cạnh MENTIONS + MEMBER_OF hoàn toàn không cần LLM.

3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?

* Gồm 6 loại trên tổng 25 câu:

  * single_hop (13 câu)

  * multi_hop (4 câu)

  * cross_component (3 câu)

  * aggregation (2 câu)

  * unanswerable (2 câu)

  * conflict (1 câu)

* Dự đoán của tôi: thường flat dễ thua ở multi_hop, cross_component, conflict, aggregation vì top-k chunk đơn lẻ khó gom đủ mảnh thông tin rải nhiều trang hoặc hai nguồn mâu thuẫn nhau.

## 1. Khám phá corpus

| Section | Số trang | 
| ----- | ----- | 
| `timeline-js` | 24 | 
| `timeline-react` | 21 | 
| `examples` | 13 | 
| `features` | 12 | 
| `installing` | 10 | 
| `basics` | 8 | 
| `best-practices` | 7 | 
| `integrations` | 6 | 
| `about` | 5 | 
| `graph-nexus` | 3 | 
| `site` | 1 | 
| **Tổng** | **110** | 

* Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41,246 ký tự) / `examples-teammessages` (105 ký tự)

* Số cặp gần trùng: 16 cặp (khác section, Jaccard trên 5-word shingles ≥ 0.5; chủ yếu là cặp song song giữa timeline-js và timeline-react, ví dụ graph-nexus-timeline-js-api ↔ graph-nexus-timeline-react-api, graph-nexus-timeline-js-accessibility ↔ graph-nexus-timeline-react-accessibility).

* Top symbol: `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` / `Chart.merge` / `Chart.options` / `Chart.setProperties` / `Graph.neighbours` (6).

Nhận xét (2–4 câu): đặc điểm nào làm chunk-level retrieval khó?

* Trùng lặp: timeline-js (24 trang) và timeline-react (21 trang) có nhiều cặp nội dung gần giống hệt nhau → top-k của flat RAG dễ bị chiếm chỗ bởi các bản sao gần trùng.

* Thông tin rải nhiều trang: một API như Chart.load (12 trang) hay Chart.layout (10 trang) nằm rải khắp basics, features, best-practices, examples, nên truy hồi vài chunk đơn lẻ dễ thiếu ngữ cảnh đầy đủ.

* Độ dài chênh lệch cực lớn: từ 105 ký tự đến 41,246 ký tự → nếu cắt cố định hoặc nhồi nguyên trang không khéo sẽ làm loãng tín hiệu BM25 hoặc tràn context.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? | 
| ----- | ----- | ----- | ----- | 
| `q01` (check WebGL support) | `graph-nexus-integrations-webgl` | 1/1 (Có) | 1/1 (Có) | 
| `q09` (open combos in map mode) | `basics-map-mode`, `basics-combos` | 1/2 (Thiếu 1) | 1/2 (Thiếu 1) | 
| `q10` (3D view with map mode) | `features-3d-view`, `basics-map-mode` | 1/2 (Thiếu 1) | 1/2 (Thiếu 1) | 
| `q11` (PDF export third-party lib) | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | **2/3 (Thiếu 1)** | **3/3 (Đủ)** | 
| `q18` (deprecation notice) | `about-deprecation-process`, `installing-upgrading` | 1/2 (Thiếu 1) | 1/2 (Thiếu 1) | 
| `q23` (combos performance + arrangement) | `about-performance`, `basics-combos`, `basics-layout-basics` | 3/3 (Đủ) | 3/3 (Đủ) | 
| **Trung bình toàn bộ 23 câu có gold** | — | **0.920** | **0.935** | 

* **Vai trò của breadcrumb và tokenizer tách `camelCase`/`dotted.names`:**

  * **Breadcrumb (`Title > H2 > H3`):** gắn tiêu đề trang và đường dẫn mục vào đầu mỗi chunk giúp chunk đứng độc lập không bị mất chủ đề, đồng thời đưa các từ khóa tiêu đề (như *PDF Export*, *Map Mode*, *Dependencies*) vào chỉ mục BM25. Nhờ giữ trọn ranh giới section và breadcrumb, `heading_chunks` đạt recall@6 cao hơn `fixed_chunks` (0.935 vs 0.920), thể hiện rõ ở `q11` (3/3 vs 2/3).

  * **Tokenizer tách `camelCase` và `dotted.names`:** tài liệu SDK chứa nhiều ký hiệu dạng `GraphNexus.webGLSupport` hay `setMapMode`. Việc tách thành cả token gốc lẫn các thành phần nhỏ (`web`, `gl`, `support`, `set`, `map`, `mode`) giúp câu hỏi ngôn ngữ tự nhiên ("check WebGL support") vẫn khớp chính xác với tên hàm API trong tài liệu.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì | 
| ----- | ----- | ----- | ----- | 
| `q01` (dừng ngay bước 1) | 1 | `answer()` | Judge đánh giá `sufficient=True` ngay sau `tool_search` ban đầu | 
| `q07` (cần thêm bước mở trang) | 2 | `open_page(graph-nexus-features-graph-centrality)` → `answer()` | Bổ sung trọn trang giúp `sufficient=True` ở bước 2 *(trên 25 câu, judge chọn `open_page`/`search` hiệu quả hơn `follow_links`; ví dụ `q13` chạy `search` bước 2 giúp tăng điểm từ 0.5 ở `flat` lên 1.0)* | 
| `q24` (unanswerable) | 3 | `search("...pricing...")` (+1) → `search("...license terms...")` (+3) → `search("...subscription...")` (+0) | Bị kẹt (`added=0`), thoát vòng lặp với `sufficient=False` và trả lời từ chối chuẩn | 

* **Chi phí so với `flat`:** `agentic` tốn trung bình **2.2 lời gọi LLM/câu** (+1.2 lời gọi so với `flat` 1.0), **2,865 in / 453 out tokens** (gấp \~1.8× `flat` 1,583 / 249), độ trễ **4.40s** (gấp 2× `flat` 2.18s) và chi phí **\$0.0005/câu** (gấp 1.67× `flat` \$0.0003/câu) để đổi lấy +2 điểm % accuracy (90% vs 88%).

## 4. Compiled wiki

* **Dòng `CONFLICT:` tìm được** (trích nguyên văn từ `data/wiki/_lint.md`, mục `export`):

  > `CONFLICT: "PDF export needs no dependency because the PDF writer is built into Nexus" [graph-nexus-features-pdf-export] vs "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins" [graph-nexus-about-security]. The third-party-libraries page also says "PDF export uses PDFKit and can also use SVG-to-PDFKit" [graph-nexus-integrations-third-party-libraries], and "Nexus has no required third-party runtime dependencies" [graph-nexus-integrations-third-party-libraries].`

* **Kiểm chứng trên trang gốc (`data/raw/`):** hoàn toàn chính xác. Trang `graph-nexus-features-pdf-export.md` (mục `## Dependencies`, dòng 20) ghi *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*, trong khi `graph-nexus-about-security.md` (dòng 27) ghi *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*

* **Chi phí index wiki (`out/index_costs.json`):** bước biên dịch 22 trang chủ đề (Haiku 5.5, `max_tokens=6000`): **22 lời gọi**, **71,746** token vào / **94,327** token ra, **367.7s**, **\$0.0543** *(tái sử dụng 110 page notes đã cache từ lượt enrich trước; toàn bộ wiki phát hiện 16 cặp near-duplicate và 40 dòng cảnh báo/mâu thuẫn)*.

## 5. Knowledge graph

Tổng cộng **967 nodes** và **3,221 edges** (chi phí extract 73 trang cuối trên Haiku 5.5 ghi trong `out/index_costs.json`: 73 calls, 113,836 in / 108,224 out tokens, \$0.0655).

| Loại node / quan hệ | Số lượng | Lớp | 
| ----- | ----- | ----- | 
| Nodes: `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) | 398 | `deterministic` | 
| Nodes: `Feature` (173), `Option` (111), `Value` (101), `Method` (57), `Component` (48), `Library` (37), `Mode` (22), `Event` (20) | 569 | `llm` | 
| Edges: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1,242 | `deterministic` | 
| Edges: `CONFIGURED_BY` (187), `REQUIRES` (157), `PART_OF` (109), `DEFAULT_IS` (72), `ALTERNATIVE_TO` (41), `INCOMPATIBLE_WITH` (37), `IGNORES` (36), `REPLACED_BY` (17) | 656 | `llm` | 
| Edges: `MENTIONED_IN` (903), `RELATED` (420) | 1,323 | `derived` | 

* **Tỉ lệ triple bị loại (trên 659 triple thô):** sai ontology **0.3%** (2/659), sai evidence **0.2%** (1/659); giữ lại 656/659 (99.5%).

* **3 triple hữu ích nhất:**

  1. `map mode -[INCOMPATIBLE_WITH]-> 3D view` `[graph-nexus-features-3d-view]` (*"Map mode is always 2D: `view3d` is ignored while a map is shown."*)

  2. `combo().open -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-basics-map-mode]` (*"Open combos are closed when transitioning to map mode"*)

  3. `PDF chart export -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]` (*"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit..."*)

* **1 triple sai lọt qua bộ lọc:** `Degree -[PART_OF]-> Size by` `[examples-centrality]` (evidence: *"Same Degree Closeness Betweenness PageRank EigenCentrality"*). Lọt lưới vì `PART_OF` nằm trong `RELATIONS` và chuỗi tên các chỉ số centrality xuất hiện nguyên văn trên trang ví dụ nên qua `evidence_ok`, dù `"Size by"` chỉ là nhãn dropdown giao diện demo chứ không phải tính năng SDK.

## 6. GraphRAG

* **`q11` (mâu thuẫn PDF):** trước khi chỉnh `textualize`, việc chỉ xếp hạng theo số cạnh `kept` (`cite_counts`) làm các trang trung tâm khác lấn át 2 trang nguồn của `PDFKit`. Sau khi kết hợp `cite_counts` cùng điểm BM25 và lấy tối đa 2 chunk đứng đầu cho các trang trung tâm (`cite_counts >= 3`), cả `graph` và `hybrid` đều giữ đủ cả 3 trang gold (`features-pdf-export`, `about-security`, `integrations-third-party-libraries`) với đầy đủ đoạn văn đối lập nhau, giúp cả hai đạt điểm tuyệt đối **`1.0`** trên `q11` (ngang `wiki`, vượt `flat` và `agentic` 0.5).

* **Bỏ hub cut-off (`HUB_DEGREE=40` → `10000`) trên `q11`:** subgraph phình gần gấp đôi từ **136 nodes / 277 edges** lên **242 nodes / 486 edges** (+78% node, +75% cạnh), kéo thêm nhiều nhiễu từ các nút trung tâm bậc cao (như `page:graph-nexus` hay `sym:Chart.load`) mà không mang lại thông tin mới hữu ích.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu, `anthropic/claude-haiku-5-5`, 0 errors):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `closed_book` | 10% | 0% | 3.34 | 1.0 | 80 / 420 | 0.0002 | 0 | 
| `flat` | 88% | 93% | 2.18 | 1.0 | 1583 / 249 | 0.0003 | 0 | 
| `agentic` | 90% | 92% | 4.40 | 2.2 | 2865 / 453 | 0.0005 | 0 | 
| `wiki` | 60% | 77% | 2.76 | 1.0 | 4848 / 350 | 0.0007 | 0 | 
| `graph` | 92% | **98%** | 2.91 | 1.0 | 4900 / 332 | 0.0007 | 0 | 
| `hybrid` | **94%** | **98%** | 2.77 | 1.0 | 5008 / 357 | 0.0007 | 0 | 

1. **Hệ thống thắng ở từng loại câu:**

   * `cross_component` (n=3): **`hybrid` thắng tuyệt đối (100%)** (so với `graph` 83%, `flat`/`agentic` 83%), nhờ kết hợp đồ thị + chunk giúp vừa giải đúng `q09` (combos + map mode) vừa giữ trọn chi tiết ở `q14`.

   * `conflict` (n=1, `q11`): **`hybrid`, `graph` và `wiki` đồng hạng nhất (100%)** (so với `flat`/`agentic` 50%), vì cả ngữ cảnh đồ thị lẫn trích đoạn đa nguồn đều đưa đủ hai phát biểu mâu thuẫn về `PDFKit` vào prompt.

   * `multi_hop` (n=4): **`hybrid` và `graph` đồng hạng nhất (88%)** (vượt `flat`/`agentic` 75%), nhờ lần theo cạnh quan hệ nối đúng các trang điều kiện – hệ quả (như `q17`).

   * `single_hop` (n=13): `agentic` dẫn đầu (**100%**) theo sát bởi `flat`/`graph`/`hybrid` (**96%**), trong khi `wiki` tụt xuống 58% do tóm tắt nén mất chi tiết cụ thể (`q02`, `q03`, `q21`).

   * `aggregation` (n=2, 75%) & `unanswerable` (n=2, 100%): `flat`, `agentic`, `graph`, `hybrid` hòa nhau.

2. **Bonus +5đ — Nhóm câu hỏi phức hợp (`multi_hop` + `cross_component` + `conflict`, n=8):**

   * Trên tập 8 câu hỏi đòi hỏi tổng hợp đa bước, liên thành phần hoặc phát hiện mâu thuẫn, **`hybrid` đạt 93.75%** (7.5/8) so với **`flat` 75.00%** (6.0/8) — mức tăng **+18.75 điểm %** (vượt ngưỡng +15pp).

   * **Dẫn chứng cụ thể:** `hybrid` nâng điểm từ `0.5` (`flat`) lên `1.0` ở 3 câu tiêu biểu: **`q09`** (`cross_component`: nối được quan hệ `combo().open` với `map mode` qua đồ thị thay vì chỉ lấy chunk rời của một trang), **`q11`** (`conflict`: giữ đủ 3 trang gold và hiển thị cả nguồn miễn phí lẫn nguồn yêu cầu `PDFKit`), và **`q17`** (`multi_hop`: truy vết đúng chuỗi phụ thuộc giữa các trang cấu hình mà top-6 BM25 đơn lẻ bỏ sót).

   * **Vì sao `q18` vẫn dừng ở `0.5`:** hai trang gold (`about-deprecation-process` và `installing-upgrading`) chủ yếu nối gián tiếp qua nút hub trung tâm `page:graph-nexus`, mà hub cut-off (`HUB_DEGREE=40`) chủ động chặn lan truyền qua hub để tránh kéo nhiễu trên toàn bộ tập câu hỏi còn lại.

3. **Recall có giải thích được accuracy không?** Recall cao là điều kiện cần nhưng **chưa đủ**: cả `graph` và `hybrid` đều đạt recall **98%**, nhưng `hybrid` nhỉnh hơn về accuracy (**94%** vs **92%**) nhờ bổ sung các chunk BM25 trực tiếp bù đắp những chi tiết văn bản mà đường đi đồ thị chưa phủ hết. Ngược lại, `flat` cũng đạt `recall=1.0` trên `q11` nhưng vẫn chỉ được `0.5` do thiếu đoạn văn đối lập từ trang thứ hai nên tự tin chọn một phía.

4. **Điểm hoà vốn (break-even):** Công thức $\text{N} = \frac{\text{Cost}_{\text{index}}}{\text{Cost}_{\text{flat}}/q - \text{Cost}_{\text{sys}}/q}$. Thực tế `wiki`, `graph` và `hybrid` (đều \$0.0007/câu) đều **đắt hơn** `flat` (\$0.0003/câu) ngay lúc hỏi (vì nạp \~4,850–5,000 tokens so với 1,583 tokens), nên mẫu số âm → **không bao giờ hoà vốn thuần về tiền token** so với `flat`. Chi phí index (\$0.054–$0.066) chỉ "đáng tiền" khi giá trị của việc tăng +6.0pp accuracy tổng thể (và +18.75pp trên câu hỏi phức hợp/mâu thuẫn) lớn hơn mức chênh $0.0004/câu.

5. **Kiểm tra tay 5 câu của judge:** kiểm tra thủ công 5 câu trên `out/benchmark.json` gồm `flat/q11` (`0.5` — bỏ qua nguồn đối lập), `wiki/q11` (`1.0` — nêu đủ hai phía mâu thuẫn), `flat/q07` (`0.5` — thiếu ý `betweenness` có hướng), `hybrid/q11` (`1.0` — chỉ rõ sự mâu thuẫn giữa built-in PDF writer và `PDFKit`/`SVG-to-PDFKit`), và `agentic/q09` (`1.0` — nêu đủ 3 ý xử lý combo trong map mode) → **đồng ý 5/5 (100%)** với điểm số của judge. Tuy nhiên, vì judge dùng cùng model với generator (`claude-haiku-5-5`), vẫn tồn tại rủi ro thiên lệch tự ưu tiên văn phong của chính mình (*self-preference*, Panickssery et al. 2024) và ưu tiên câu trả lời dài (*verbosity bias*, Zheng et al. 2023).

6. **Giới hạn & khoảng tin cậy bootstrap 95% (1,000 lần lấy mẫu lại trên 25 câu):**

   * `flat - closed_book`: **+78.0pp**, 95% CI `[+66.0pp, +92.0pp]` (có ý nghĩa thống kê).

   * `wiki - flat`: **−28.0pp**, 95% CI `[−48.0pp, −8.0pp]` (không chứa 0 → `wiki` kém hơn `flat` rõ rệt).

   * `hybrid - flat`: **+6.0pp**, 95% CI `[−2.0pp, +14.0pp]`; `graph - flat`: **+4.0pp**, 95% CI `[−6.0pp, +14.0pp]`; `agentic - flat`: **+2.0pp**, 95% CI `[−4.0pp, +8.0pp]` — các khoảng đều chạm/chứa 0 do cỡ mẫu toàn cục 25 câu (nhóm `conflict` n=1, giá token theo OpenRouter Haiku 5.5, judge dùng cùng model với generator nên vẫn tiềm ẩn thiên lệch tự ưu tiên văn phong).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty (\~100–500 trang), tôi sẽ chọn **hybrid RAG (GraphRAG + heading BM25)** cho hệ thống trợ lý kỹ thuật cần độ chính xác cao nhất (**94%**, đặc biệt vượt trội ở câu hỏi liên thành phần, nhiều bước và phát hiện mâu thuẫn), trong khi dùng **flat RAG** làm phương án mặc định khi ưu tiên chi phí thấp và tốc độ tối đa (**88%**, nhanh nhất 2.18s, rẻ hơn 2.3×); đồng thời chạy **compiled wiki lint** định kỳ trong CI để rà soát mâu thuẫn tài liệu chứ không dùng wiki thay thế retrieval trực tiếp."*

Lý do từ số liệu mục 7: `hybrid` dẫn đầu toàn bảng ở **94% accuracy** và **98% recall** chỉ với **1 lời gọi LLM** (2.77s — nhanh hơn cả `agentic` 4.40s), đặc biệt bứt phá **+18.75pp** trên nhóm câu hỏi phức hợp/mâu thuẫn (`q09`, `q11`, `q17`). Tuy nhiên, nếu bài toán chủ yếu là tra cứu đơn giản và nhạy cảm chi phí ở quy mô lớn, `flat` vẫn là lựa chọn kinh tế nhất (\$0.0003/câu so với $0.0007/câu của `hybrid` và không tốn chi phí dựng đồ thị ban đầu). Riêng `wiki` tuy chỉ đạt 60% khi trả lời trực tiếp, nhưng là công cụ kiểm toán tài liệu rất rẻ (\~\$0.05) để phát hiện sớm xung đột giữa các trang.

## 9. Bonus — Global summaries (Louvain + GraphRAG Global Search)

Triển khai trong `kb/global_rag.py` theo cơ chế Global Search của Microsoft GraphRAG (Edge et al., arXiv:2404.16130): gom cộng đồng bằng `networkx.community.louvain_communities` trên đồ thị vô hướng bỏ cạnh cấu trúc (`SKIP_RELATIONS`) → tìm được **40 cộng đồng**, tóm tắt **20 cộng đồng** có ≥ 5 node (chi phí index một lần: **20 calls**, **51,567 in / 28,383 out tokens, 134.9s, \$0.0193**). Lúc hỏi thực hiện **Map-Reduce** qua 20 bản tóm tắt (20 map calls + 1 reduce call).

| Hệ thống | `q07` (centrality direction) | `q21` (unsupported languages) | TB `aggregation` | Recall | Cost / q | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `flat` / `agentic` / `graph` / `hybrid` | 0.5 | 1.0 | **75%** | 100% | \$0.0003–$0.0007 | 
| `wiki` | 0.5 | 0.0 | 25% | 100% | \$0.0007 | 
| **`global_louvain` (Bonus)** | **1.0** | 0.5 | 75% | **100%** | \$0.0031 (21 calls) | 

* **Nhận xét:** `global_louvain` là **hệ thống duy nhất đạt 1.0 tuyệt đối trên `q07`** (mọi hệ thống khác chỉ 0.5) nhờ tóm tắt cộng đồng gom trọn bộ `PageRank`, `Betweenness (directed:true)` và `EigenCentrality` vào một ngữ cảnh mạch lạc. Ngược lại, ở `q21`, bước nén triple + tóm tắt cộng đồng làm mất danh sách chi tiết tên ngôn ngữ cụ thể (*Bangla, Burmese, Hindi, Thai*) nên đạt `0.5` dù `recall=100%` (tương tự `wiki`), đồng thời Map-Reduce tốn 21 lời gọi/câu (\~10× `flat`). Điều này xác nhận Global Search phát huy tốt nhất cho câu hỏi tổng hợp cấp khái niệm nhưng cần kết hợp chunk gốc khi cần liệt kê chi tiết nguyên văn.