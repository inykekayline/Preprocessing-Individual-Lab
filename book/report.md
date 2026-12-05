# Báo cáo tổng hợp

Chương này tổng hợp kết quả của hai phần, so sánh các kỹ thuật đã thử và thảo luận lý do chọn từng bước của pipeline. Mọi con số dưới đây được tính trong các chương trước (biến `results` cuối mỗi notebook) với seed cố định 42, nên có thể kiểm tra lại bằng cách build lại sách.

## 1. Tóm tắt hai bộ dữ liệu

| | Phần (a): weatherAUS | Phần (b): Twitter US Airline Sentiment |
|---|---|---|
| Loại dữ liệu | Bảng: 16 thuộc tính số, 5 phân loại | Văn bản ngắn (tweet) |
| Kích thước | 145.460 dòng, 23 cột | 14.640 tweet |
| Nhãn | `RainTomorrow`: Yes 22%, No 78% | negative 63%, neutral 21%, positive 16% |
| Vấn đề chính | 10,3% ô bị thiếu, thiếu theo trạm (MAR); phân phối lệch; đa cộng tuyến | Nhiễu mạng xã hội (mention, URL, hashtag); từ vựng đuôi dài; lệch lớp |
| Chỉ số đánh giá | F1 của lớp mưa, ROC-AUC | F1-macro |

## 2. Phần (a): pipeline dữ liệu bảng

### 2.1. Các phát hiện EDA quyết định lựa chọn

| Phát hiện | Bằng chứng | Hệ quả |
|---|---|---|
| Không thuộc tính nào có phân phối chuẩn | D'Agostino-Pearson: p ≈ 0 cho cả 16 cột | Không dùng Z-score để phát hiện ngoại lai một cách máy móc; cân nhắc phép biến đổi trước khi chuẩn hóa |
| `Rainfall`, `Evaporation` lệch rất mạnh | skew 9,8 và 3,8 | Biến đổi $\log(1 + x)$ |
| Đa cộng tuyến mạnh | `MaxTemp` và `Temp3pm` r = 0,985; `Pressure9am` và `Pressure3pm` r = 0,961 | Theo dõi VIF; ưu tiên mô hình chịu được đa cộng tuyến; không cần loại vì không làm giảm F1 |
| Dữ liệu thiếu không phải MCAR | Little's test p ≈ 0; 19/49 trạm không bao giờ đo nắng; Cramér's V giữa việc thiếu và `Location` từ 0,78 đến 0,91 ở các cột thiếu nhiều | Không xóa dòng thiếu (chỉ 38,8% dòng đầy đủ, và xóa sẽ loại cả trạm); điền khuyết có điều kiện và thêm biến chỉ thị thiếu |

### 2.2. So sánh kỹ thuật và lựa chọn

**Điền khuyết.** Che thêm 10% ô theo MCAR trên mẫu 8.000 dòng, lặp 3 lần:

| Chiến lược | RMSE (đơn vị độ lệch chuẩn) |
|---|---|
| MICE | **0,537** |
| kNN, k = 10 | 0,626 |
| kNN, k = 5 | 0,676 |
| kNN, k = 3 | 0,744 |
| Mean | 0,984 |
| Median | 0,992 |
| Mode | 1,213 |

Các phương pháp điền một hằng số có sai số bằng chính độ lệch chuẩn của cột, vì chúng bỏ qua thông tin từ các cột khác. MICE và kNN khai thác tương quan giữa các cột (đã thấy ở EDA) nên giảm sai số 24 đến 45% so với Mean. MICE vừa chính xác nhất vừa nhanh hơn kNN khoảng 5 lần và mở rộng được cho hơn 110 nghìn dòng, nên được chọn.

**Ngoại lai.** Tỉ lệ phát hiện khác nhau rất xa giữa các phương pháp: IQR 24,2%, Z-score 5,2%, Isolation Forest đúng bằng `contamination` (1%, 5%, 10%), LOF dưới 1%, DBSCAN 1,3%. Độ trùng lặp thấp (Jaccard lớn nhất 0,34). Điểm quyết định là tỉ lệ mưa ngày mai trong nhóm ngoại lai từ 32 đến 60%, so với 22% trên toàn mẫu: các "ngoại lai" chủ yếu là ngày thời tiết cực đoan có thật, và mang thông tin về nhãn. Loại chúng theo IQR làm thay đổi phân phối 15/16 cột (kiểm định KS). Vì vậy pipeline **giữ ngoại lai** và giảm ảnh hưởng bằng phép log.

**Chuẩn hóa.** F1 của Logistic Regression gần như không đổi giữa Min-Max, Z-score, Robust và Quantile (0,589 đến 0,592), vì chuẩn hóa tuyến tính không đổi lời giải của mô hình tuyến tính. Khác biệt nằm ở mức đồng nhất phương sai (Levene) và hình dạng phân phối: Min-Max và Robust còn làm chênh lệch phương sai tệ hơn dữ liệu gốc do `Rainfall`. Tổ hợp **$\log(1 + x)$ + Z-score** đạt F1 cao nhất (0,602) vì phép log làm quan hệ giữa lượng mưa và nhãn gần tuyến tính hơn.

**Mã hóa.** One-Hot cho F1 cao nhất (0,614) nhưng tạo 93 cột. Trong các phương pháp chỉ tạo 1 cột, Target encoding tốt nhất (0,606), Ordinal và Frequency kém nhất (khoảng 0,601) vì áp đặt thứ tự giả hoặc gộp các trạm có cùng tần suất. Không phương pháp nào gây đa cộng tuyến nghiêm trọng (VIF của phần mã hóa đều dưới 5). Pipeline dùng **Target encoding có cross-fitting cho `Location`** (49 giá trị) và **One-Hot cho hướng gió** (16 giá trị). Tổ hợp này đạt F1 0,603, không cao hơn Target encoding cho cả 4 cột (0,606): phần F1 mà One-Hot hơn các cách khác đến từ One-Hot của `Location`, còn One-Hot cho hướng gió được chọn vì không áp đặt thứ tự giả, không phải vì F1. Kiểm định chi-square trên 5 cột phân loại gốc cho thấy cùng điều đó: Cramér's V với nhãn là 0,31 cho `RainToday`, 0,16 cho `Location`, và chỉ 0,10 đến 0,13 cho ba cột hướng gió.

**Lựa chọn đặc trưng.** Các phương pháp thống kê (ANOVA, Chi-square, MI) và dựa trên mô hình (Random Forest, Gradient Boosting) đồng thuận về nhóm đặc trưng mạnh: `Humidity3pm`, `Sunshine`, `Cloud3pm`, `Rainfall`, `Pressure3pm`. F1 bão hòa sau khoảng 10 đặc trưng (0,585) và chỉ đạt 0,588 với cả 69 đặc trưng. Vì số đặc trưng nhỏ so với số dòng, pipeline giữ toàn bộ và lưu danh sách của RFECV (53 đặc trưng, loại chủ yếu các cột one-hot hướng gió) để dùng khi cần mô hình gọn hơn. Giảm chiều dùng PCA và t-SNE; UMAP không được dùng vì `umap-learn` không thuộc danh sách thư viện được phép.

### 2.3. Kết quả cuối và mất cân bằng lớp

Logistic Regression trên dữ liệu đã tiền xử lý, đánh giá trên tập test chưa từng dùng:

| Phương pháp | Precision | Recall | F1 (lớp mưa) | F1-macro | ROC-AUC |
|---|---|---|---|---|---|
| Không resampling | 0,733 | 0,514 | 0,604 | 0,756 | 0,875 |
| SMOTE | 0,534 | 0,774 | 0,632 | 0,746 | 0,873 |
| ADASYN | 0,497 | 0,815 | 0,617 | 0,728 | 0,871 |
| Random Under-sampling | 0,532 | 0,785 | 0,634 | 0,747 | 0,875 |

Resampling (chỉ trên tập train) đánh đổi precision lấy recall, còn ROC-AUC gần như không đổi: nó dịch chuyển ngưỡng quyết định chứ không thêm thông tin. Chọn phương pháp nào phụ thuộc vào chi phí của việc bỏ sót một ngày mưa so với báo nhầm.

## 3. Phần (b): pipeline văn bản

### 3.1. Các phát hiện EDA

- Tweet tiêu cực dài hơn rõ rệt (trung vị 21 từ so với 14 từ; Mann-Whitney U, p ≈ $10^{-260}$). Neutral và positive không khác nhau về độ dài (p = 0,07).
- Mỗi lớp có từ vựng đặc trưng rõ: `cancelled`, `delayed`, `hold`, `bag` (tiêu cực); `thanks`, `great`, `love` (tích cực); câu hỏi và yêu cầu (trung tính).
- Từ vựng tuân theo định luật Zipf ($s = 1{,}27$, $R^2 = 0{,}98$), 50,7% từ chỉ xuất hiện một lần.

### 3.2. So sánh kỹ thuật và lựa chọn

| Bước | So sánh chính | Lựa chọn |
|---|---|---|
| Chuẩn hóa | Từ vựng giảm 58,9% (25.936 xuống 10.655); bước loại ký tự đặc biệt và số đóng góp nhiều nhất (49%) | Đủ 7 bước; giữ từ trong hashtag; chỉ bỏ số đứng riêng |
| Tokenization | Word: OOV 3,5%; Sentence: OOV 85%; Character: 201 ký tự, chuỗi dài gấp 4,7 lần; BPE: OOV 0,09%, chuỗi dài hơn word 10% | Word-level (dễ giải thích, phù hợp BoW, TF-IDF, Word2Vec) |
| Stop words | NB F1-macro: giữ nguyên 0,664; loại hết 0,653; loại nhưng giữ phủ định (`no`, `not`, `nor`, `n't`) 0,659. So sánh trên token sau `word_tokenize`, nên thêm `n't` vào danh sách NLTK | **Giữ nguyên** |
| Stemming, lemmatization | Collision rate: Porter 37%, Snowball 37%, Lemmatizer 29%; F1 0,725 đến 0,730 | Porter (F1 cao nhất, nhanh) |
| Vector hóa | F1-macro: BoW 0,721; TF-IDF (1) 0,728; TF-IDF (1, 2) **0,749**; TF-IDF (1, 3) 0,745; Word2Vec 0,677 | TF-IDF n-gram (1, 2) |
| [Nâng cao] Sentence Transformer | all-MiniLM-L6-v2 so với TF-IDF (1, 2): silhouette cụm K-Means 0,080 so với 0,00; ARI 0,078 so với -0,026; Linear SVM F1-macro **0,754** so với 0,742 | Giữ TF-IDF (1, 2): chỉ kém 1,2 điểm F1, nhanh hơn nhiều, không cần mô hình 90 MB, giải thích được |

Pipeline cuối đạt **F1-macro 0,744 trên tập test**, khớp với cross-validation trên train (0,749).

## 4. Thảo luận

**Kỹ thuật "chuẩn" không phải lúc nào cũng tốt hơn.** Ba kết quả đi ngược thói quen phổ biến:

1. *Xóa ngoại lai* làm hại dữ liệu thời tiết vì ngoại lai chính là tín hiệu cần dự đoán. Câu hỏi đúng không phải "điểm này có bất thường không" mà là "điểm này là lỗi đo hay hiện tượng thật".
2. *Loại stop words* làm giảm hiệu năng phân tích cảm xúc. Stop words trong dữ liệu này có MI trung bình với nhãn cao gấp hơn 4 lần các từ khác: từ phủ định (`n't`, `not`, `no`, ba stop words có MI cao nhất) mang cảm xúc, từ hỏi (`can you`, `is there`) đánh dấu tweet trung tính. TF-IDF đã tự giảm trọng số các từ quá phổ biến qua IDF, nên việc loại thủ công là thừa.
3. *Biểu diễn có cấu trúc cụm đẹp hơn chưa chắc phân loại tốt hơn.* Word2Vec có silhouette cao nhất nhưng F1 thấp nhất; TF-IDF có silhouette gần 0 nhưng F1 cao nhất. Silhouette đo cấu trúc theo mọi chiều như nhau, còn bộ phân loại chỉ cần vài hướng phân biệt. Ngược lại, Sentence Transformer (mục [Nâng cao]) tốt hơn TF-IDF ở cả silhouette lẫn F1, vì nó được huấn luyện trước trên hơn 1 tỉ cặp câu để đặt các câu cùng nghĩa gần nhau; nhưng cụm K-Means trên nó vẫn gần như không trùng với nhãn (ARI 0,08), vì cấu trúc tự nhiên của tweet hàng không là chủ đề chứ không phải cảm xúc.

**Đánh giá có kiểm soát quan trọng hơn trực giác.** Mỗi lựa chọn trong pipeline dựa trên một phép đo định lượng: RMSE trên giá trị thiếu nhân tạo, KS test trước và sau khi loại ngoại lai, F1 cross-validation. Nhiều khác biệt rất nhỏ (chuẩn hóa, stemming chênh nhau dưới 0,5 điểm F1, cùng cỡ với độ dao động giữa các fold). Khi đó, lựa chọn dựa trên tiêu chí phụ: tốc độ, khả năng giải thích, khả năng mở rộng.

**Chống rò rỉ dữ liệu.** Ở cả hai phần, tập test được tách trước mọi bước tiền xử lý. Mọi tham số (trung bình, mô hình MICE, bảng Target encoding, từ vựng TF-IDF, mô hình BPE và Word2Vec) chỉ học trên train. Target encoding dùng cross-fitting để mỗi dòng train không "nhìn thấy" nhãn của chính nó. Resampling chỉ áp dụng trên train. Nhờ vậy kết quả trên test (F1 0,604 và F1-macro 0,744) khớp với cross-validation, không bị thổi phồng.

**Hạn chế và hướng phát triển.**

- Phần (a), về phương pháp đo: kiểm định KS so sánh mẫu gốc với tập con của chính nó nên hai mẫu không độc lập (kiểm định trở nên bảo thủ); xếp hạng đặc trưng và F1 theo số đặc trưng được tính trên cùng một mẫu nên hơi lạc quan; trong bảng so sánh mã hóa, Target encoder được fit trước khi chạy CV nên có rò rỉ nhẹ (pipeline cuối không bị). Các sai lệch này nhỏ so với khác biệt giữa các phương pháp và không đổi kết luận, nhưng cách làm chặt chẽ là đặt mọi bước học từ dữ liệu vào `Pipeline` để fit lại trong từng fold.
- Phần (a), việc chưa làm: đa cộng tuyến được phát hiện nhưng chưa xử lý; các đặc trưng chênh lệch đề xuất ở EDA (`TempDiff`, `PressureDiff`) chưa được thử và VIF lớn nhất vẫn khoảng 52 đến 56, nên hệ số của Logistic Regression cho các cột nhiệt độ và áp suất không ổn định để diễn giải. Một số thí nghiệm (kNN imputation, LOF, DBSCAN, t-SNE) chạy trên mẫu con để giữ thời gian build hợp lý. Có thể khai thác thêm cấu trúc thời gian (giá trị ngày hôm trước của cùng trạm) để điền khuyết và tạo đặc trưng; mô hình phi tuyến (Gradient Boosting) có thể tăng F1.
- Phần (b): POS tagger và WordNet được huấn luyện trên văn bản chuẩn nên kém chính xác với tweet. Emoji và emoticon bị loại ở bước ký tự đặc biệt trong khi chúng mang cảm xúc; có thể chuyển chúng thành từ (`:)` thành `smile`) thay vì xóa. Sentence embedding (mục [Nâng cao]) đã cải thiện F1-macro khoảng 1,2 điểm; tinh chỉnh (fine-tune) một mô hình ngôn ngữ trên chính dữ liệu này có thể cải thiện thêm lớp trung tính, lớp khó nhất hiện nay (F1 0,65).
