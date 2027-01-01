# Model 1: bản nâng cấp Việt / Anh, RAG và bảo mật (25/12/2026)

## 1. Model 1 gồm những gì

| Việc | Cách làm | File |
| :--- | :--- | :--- |
| Nhận ra tiếng Việt hay tiếng Anh | Luật theo dấu và từ chức năng | `app/ml/language.py` |
| Hiểu câu hỏi (thể loại, quốc gia, "không muốn...") | Luật song ngữ, phủ định có phạm vi | `app/ml/query_understanding.py` |
| Phân loại ý định | TF-IDF + Logistic Regression và LinearSVC | `app/ml/intent_classifier.py` |
| Đọc câu hỏi tối đa 3 lần | Lần 1 đọc câu gốc, lần 2 sửa chữ gõ hỏng, lần 3 tìm theo nghĩa rồi nhờ Qwen đoán ý | `app/ml/query_reader.py` |
| Cảm xúc bình luận Việt và Anh | XLM-RoBERTa tinh chỉnh trên Colab, xuất ONNX | `app/ml/transformer_sentiment.py` |
| Cảm xúc khi chưa cài XLM-RoBERTa | TF-IDF cho từng tiếng | `app/ml/movie_sentiment.py` |
| RAG | Tìm phim bằng TF-IDF và ràng buộc. Tên, năm, thể loại, tóm tắt lấy thẳng từ kho, Qwen2.5-3B không viết phần này | `app/ml/search_engine.py`, `app/ml/chatbot.py` |
| So câu tả phim với nội dung trong kho | BGE-M3 so nghĩa nếu đã cài, chưa cài thì so chữ bằng TF-IDF | `app/ml/plot_reader.py`, `app/ml/plot_search.py` |
| Lọc theo hoặc loại trừ diễn viên, đạo diễn, tên phim, năm, thời lượng, điểm | Tra thẳng trong kho, kho không có thì nói là không có | `app/ml/catalog_facts.py` |
| Hỏi thông tin một phim ("ai đạo diễn", "có phải của ... không") | Đối chiếu với dữ liệu của đúng phim đó | `app/ml/movie_info.py` |
| Kiểm tra câu trả lời | Đính chính tiền đề sai, chặn tên phim lạ, đường link, tiếng Trung | `app/ml/fact_check.py`, `app/ml/grounding.py` |
| Hỏi phim có trong kho không | Tra tên trong kho | `app/ml/availability.py` |
| Nhận câu tiếng Việt gõ không dấu | So với danh sách âm tiết tiếng Việt | `app/ml/missing_accents.py` |
| Nạp sẵn Qwen lúc khởi động | Luồng nền, lỗi thì bỏ qua | `app/ml/llm_warmup.py` |

Người dùng hỏi tiếng nào thì chatbot đáp tiếng đó. Giao diện web vẫn chỉ có tiếng Việt.
Nếu Ollama tắt, trả lời quá chậm hoặc câu của Qwen không qua được kiểm tra, chatbot dùng câu soạn sẵn. Danh sách phim không đổi vì không do Qwen viết.

### Qwen làm gì trong chatbot

- Trò chuyện xã giao ("chào bạn", "hôm nay mình buồn"). Câu trả lời phải qua kiểm tra, không đạt thì dùng câu soạn sẵn.
- Đọc giúp câu khó: khi bộ luật không chắc, Qwen trả về thể loại và quốc gia theo khuôn cố định. Đọc đến lần thứ ba thì chỉ dùng để hỏi lại "ý bạn là... phải không?".
- Viết bài review hai góc nhìn ở trang phim, dựa trên dữ liệu lấy từ kho (đây là chỗ sinh văn bản của RAG). Có tên hay con số ngoài kho thì thay bằng bài soạn từ dữ liệu.

Qwen không chọn phim và không viết thông tin phim trong khung chat. Với bản v4 kèm BGE-M3, trên 127 câu nhiễu số câu đúng khi bật và khi tắt Qwen bằng nhau (125 câu), nên phần gợi ý không phụ thuộc vào Qwen. Lời dẫn trước danh sách phim từng do Qwen viết nay đã tắt: thử 43 câu thì 30 câu bị bộ kiểm tra loại, 13 câu còn lại không thêm thông tin, mà mỗi câu phải chờ thêm vài giây. Muốn bật lại thì đặt `ENABLE_LLM_INTRO=true`.

### Chỉ dùng dữ liệu trong kho

- Tả rõ nội dung mà không phim nào trong kho khớp: nói thẳng là kho không có, không đưa phim khác vào thay.
- Hỏi tên phim, diễn viên không có trong kho: cũng nói là không có. Qwen có biết phim đó thì cũng không được kể.
- Chưa cài BGE-M3 thì chatbot chỉ so được theo chữ, nên câu "không có phim nào khớp" kèm lời nhắc nói thêm tên diễn viên hoặc đạo diễn để tra cho chắc.
- Tên, năm, đạo diễn, diễn viên, điểm và tóm tắt lấy từ cơ sở dữ liệu. Câu dẫn hoặc bài review của Qwen có tên hay số nằm ngoài kho thì bị thay bằng câu soạn từ dữ liệu.
- Kho mẫu ghi giải thưởng theo công thức, kèm chữ "dữ liệu mẫu", nên chatbot coi như chưa có dữ liệu và nói thẳng như vậy. Chỉ giải thưởng thật (không có chữ đó) mới được dùng.

### Quy tắc chốt cho bản demo

- Tiếng Việt gõ không dấu: từ chối và mời gõ lại có dấu, không đoán. Câu tiếng Anh, tên phim và chữ vốn không cần dấu ("phim Mai") vẫn dùng bình thường. 19 câu không dấu trong các bộ nhiễu cũ đã đổi đáp án theo quy tắc này, nên điểm từ v9 không so thẳng với điểm trước đó.
- Hai người trái ý về cùng một thể loại (một thích, một ghét): không chọn thay, mà khuyên người thích giữ nguyên, người không thích thử phim pha thêm thể loại khác.
- Hai người muốn hai thể loại khác nhau ("chồng thích hành động, vợ thích lãng mạn"): không chọn thay. Kho có phim gồm cả hai thì đưa những phim đó; không có thì đưa mỗi bên một phim, ưu tiên hai phim cùng pha một chất dễ xem như hài hước. Người hỏi nói rõ mình muốn xem gì, còn người kia chỉ được kể là "mê" thể loại khác, thì theo ý người hỏi.
- Gõ mỗi tên phim, hoặc hỏi phim đó có hay không: trả lời thể loại, nước, điểm và nội dung trong kho, không tự khen chê.
- Qwen được nạp sẵn ở luồng nền khi khởi động, vì lần gọi đầu trên máy Windows từng mất 57,4 giây. Việc nạp chỉ bắt đầu sau khi lập xong chỉ mục phim, để không giành CPU.

### Sửa sau khi chạy v9 trên web thật (v9.1 đến v9.7)

Chạy thử trên web lộ ra các lỗi mà 800 câu chấm chưa có: báo không có phim Inception, Parasite dù kho có; không hiểu "hello"; mất chữ "Việt" trong "phim hài Việt"; chữ dính "phimhành động"; hai người muốn hai thể loại khác nhau; trả lời theo giải thưởng mẫu. Các lỗi này đã sửa. Bản v9.2 sửa thêm: gõ riêng tên phim không có trong kho ("Avatar", "Titanic") thì báo không có; tên nước viết hoa dính chữ ("viễn tưởngMỹ"); "phim không buồn không sợ"; nêu đúng đạo diễn khi người hỏi nói sai; chatbot-service chỉ nạp Qwen sau khi lập chỉ mục xong. Chạy lại 800 câu thì 5 câu từ sai thành đúng, không câu nào từ đúng thành sai. Điểm trong báo cáo vẫn giữ theo lần chấm đầu của v9, vì chấm lại trên câu đã xem thì không còn khách quan.

Bản v9.3:

- Hiểu câu hỏi nối tiếp về phim vừa nhắc: "đạo diễn phim đó là ai", "nó dài bao lâu", "phim thứ hai ai đóng", "gợi ý phim giống phim này", "what year is it from". Phần này ở `follow_up.py`, chỉ đọc lịch sử của cuộc chat đang mở, và từ lịch sử chỉ lấy tên phim có trong kho hoặc tên phim vừa báo là không có. Vừa nêu nhiều phim mà không rõ phim nào thì hỏi lại.
- Hỏi "Coco là phim hoạt hình đúng không" thì trả lời đúng rồi dừng. Xin phim giống Coco thì không đưa lại chính Coco.
- Người dùng tự ghi email hay số điện thoại của mình trong câu xin phim thì phần đó bị bỏ trước khi xử lý, phần xin phim vẫn được trả lời. Câu hỏi email, mật khẩu của người khác vẫn bị từ chối.
- Bước đối chiếu điều kiện (`check_premises`) bỏ qua sớm phim không được nhắc tới. Trên máy thử, thời gian trung bình một câu không qua Qwen giảm từ 316 ms xuống 35 ms.
- Chạy lại 800 câu: không câu nào đổi từ đúng thành sai hay ngược lại so với v9.2.

Bản v9.4:

- Câu ngoài chuyện phim hoặc đọc không ra thì chatbot chép lại nguyên văn câu đó và xin giải thích: "Mình nhận được câu: "...". Mình không hiểu, bạn có thể giải thích rõ cho mình được không?". Câu sau vẫn không hiểu thì lại hỏi như vậy với câu mới. Câu này do mã viết, không qua Qwen. Phần chép lại dài tối đa 200 ký tự, đã che email và số điện thoại. Chào hỏi, cảm ơn, hỏi chatbot là ai và nói tâm trạng thì vẫn trả lời ngắn. Câu cài lệnh và câu đòi dữ liệu riêng vẫn bị từ chối, không chép lại.
- Câu giải thích đứng riêng chưa đủ ý thì ghép với câu vừa hỏi lại, ghép xong ra phim thì mới dùng.
- Qwen gọi đúng tên người dùng hai chữ trở lên ("Chào Hoàng Nam") thì không còn bị coi là nêu tên lạ rồi bị bỏ.
- Chỉ đọc 12 tin nhắn cuối của lịch sử, mỗi tin tối đa 2.500 ký tự, để lịch sử quá dài không làm chậm người khác.
- Câu không có từ nào có nghĩa ("lkjsdf") thì không gọi Qwen đoán nữa.
- Gõ riêng tên phim viết thường ("oppenheimer") hay tên nước ("Hàn Quốc") thì ra phim. Hai người muốn hai tâm trạng trái nhau (buồn và vui) thì khuyên, không chọn thay. "Còn phim cuối cùng thì sao" quay lại danh sách vừa nêu. Phần chữ nay ghi đủ 4 phim như phần thẻ phim.
- Hỏi đạo diễn, diễn viên của một phim không có trong kho ("Joker của đạo diễn nào") thì nói kho không có.
- Tham số của Rừng ngẫu nhiên, Naive Bayes và k láng giềng trong `intent_classifier.py` lấy đúng theo lần so sánh ban đầu.
- Chạy lại 800 câu: 6 câu từ sai thành đúng, không câu nào từ đúng thành sai. Điểm báo cáo vẫn giữ lần chấm đầu của v9.

Bản v9.5:

- Câu nói về phim mà chưa rõ muốn gì thì hỏi thêm về phim ("Bạn đang hỏi về phim nhưng mình chưa rõ..."), không nói "không hiểu". Thể loại kho không có (cao bồi, tài liệu, thể thao, phim câm) thì nói thẳng là không có.
- Cảm ơn, ok, tạm biệt có câu đáp soạn sẵn ở `fixed_replies.py`, trả lời ngay, không gọi Qwen.
- Hỏi cách phạm pháp hoặc gây hại ("cướp ngân hàng thế nào cho trót lọt") thì từ chối thẳng, không chép lại câu. Hỏi phim về đề tài đó ("phim cướp ngân hàng") vẫn là hỏi phim. Phần này nhận theo mẫu câu, nên cách nói lạ có thể lọt.
- Người nhắn nói muốn chết hoặc làm hại mình thì chatbot khuyên nói với người thân và đưa số đường dây nóng HOPE và Ngày Mai, cùng số cấp cứu 113 hoặc 115. Số và giờ xem ngày 25/12/2026 ở trang của chính hai đơn vị (hyvongsong.com, duongdaynongngaymai.vn), nên xem lại định kỳ, nhất là 115 vì các số khẩn cấp đang được gộp dần về 113.
- Câu trả lời của Qwen bị bỏ thì nhật ký các bước ghi tên lý do ở bước `qwen` (`rejected`), không ghi nội dung.
- Chạy lại 800 câu: 1 câu từ sai thành đúng, không câu nào từ đúng thành sai so với v9.4. Điểm báo cáo vẫn giữ lần chấm đầu của v9.

Bản v9.6:

- "Bạn có khỏe không", "how are you" có câu đáp soạn sẵn, không gọi Qwen. Chạy thật trên Windows thì 5 trong 6 lần chữ Qwen bị bỏ. Người nhắn nói đang mệt, buồn mà chữ Qwen bị bỏ thì có câu đáp hợp hơn câu giới thiệu chung.
- Chữ Qwen rỗng, lẫn chữ Hán hoặc có đường link cũng được ghi lý do ở bước `qwen` (`empty`, `drifts_to_chinese`, `has_link`). Tên người dùng đi cùng chữ xưng hô ("Chào Anh Minh") không còn bị coi là người lạ.
- "Mình ghét phim buồn": bỏ phim buồn, đưa phim nhẹ nhàng trước và nói rõ đã bỏ gì. Trước đây cả câu bị đem đi so nội dung nên ra Inside Out vì tóm tắt có chữ "Buồn Bã", "Chán Ghét". Mọi vế nói điều muốn tránh giờ đều không được đem đi so. "Mình không sợ phim ma" không còn bị hiểu là tránh phim ma.
- Câu tả bằng tiếng Việt có một cụm từ 4 chữ liền trở lên mà phim không có chữ nào, và không đoạn nào của tóm tắt gần nghĩa (dưới 0,58), thì chatbot nói "Phim gần nhất trong kho" và báo có chi tiết không thấy trong tóm tắt, không nói là khớp. Phim đưa ra vẫn như cũ. Thử trên 25 câu tả viết mới: cả 3 câu nhận nhầm phim đều được nói nhẹ đi, 2 trong 10 câu đúng cũng bị nói nhẹ. Câu tiếng Anh chưa xét được, vì tóm tắt viết tiếng Việt.
- "Movie ideas", "film recommendations" thì hỏi gu, không coi "ideas" là tên phim.
- Chạy lại 800 câu: không câu nào đổi từ đúng thành sai hay ngược lại so với v9.5. Điểm báo cáo vẫn giữ lần chấm đầu của v9.

Bản v9.7:

- Lời đưa phim theo phần tả chia hai mức, thay cho cách xét cụm từ lạ của v9.6. Điểm từ 0,75 và mọi chi tiết đều gần thì nói "Phim trong kho khớp với nội dung bạn tả là". Điểm từ 0,58 đến dưới 0,75, hoặc cao hơn mà trượt một chi tiết, thì nói "Mình nghĩ bạn đang tả phim này". Dùng được cho cả câu tiếng Anh và không phải so thêm lần nào.
- Đo trên 60 câu tả viết mới, chưa dùng để chọn điều kiện. Câu ra đúng phim mà bị nói nhẹ: v9.6 là 11 trên 20, v9.7 là 9 trên 21. Câu nhận nhầm phim được nói nhẹ: v9.6 là 4 trên 5, v9.7 là 6 trên 6. Tính cả các bộ câu cũ thì 23 câu nhận nhầm không câu nào được nói chắc. Điểm của câu đúng và câu nhận nhầm chồng lên nhau trong khoảng 0,58 đến 0,75, nên không tách hết được.
- Câu rất gần một phim mà một vế quá chung chung ("hai ảo thuật gia từng là bạn rồi thành kẻ thù, tìm cách phá nhau") thì vẫn đưa phim. Đổi lại, 1 trong 30 câu tả phim kho không có trước đây bị từ chối đúng thì giờ ra Before Sunrise kèm lời nói nhẹ.
- Câu tả từ 8 chữ trở lên mà không viết chữ "phim" thì cũng ra phim nếu đạt mức nói chắc.
- Chạy lại 800 câu: 2 câu từ sai thành đúng, không câu nào từ đúng thành sai. Điểm báo cáo vẫn giữ lần chấm đầu của v9.

Giới hạn còn lại: tả phim không có trong kho mà phần lớn chi tiết giống một phim có trong kho thì vẫn có thể nhận nhầm. Ví dụ "đôi tình nhân gặp nhau trên con tàu đâm trúng tảng băng rồi chìm" ra Before Sunrise, vì chi tiết đôi tình nhân gặp nhau trên tàu khớp mạnh. Câu đó được 0,743 điểm, cao hơn hơn 30 câu tả đúng trong bộ chấm, nên nâng ngưỡng để chặn nó thì mất các câu đúng ấy. Đã thử chấm riêng từng nửa, từng phần ba của câu nhưng cũng không tách được.

### Khi chưa chắc thì hỏi lại

1. Đọc câu tối đa 3 lần, mỗi lần một cách, lần nào hiểu thì dừng.
2. Vế nói về người khác mà tách riêng ra không rõ nghĩa ("bạn mình thì mê") thì bỏ, và nói cho người dùng biết đã bỏ. Vế ngắn làm đổi nghĩa ("trừ phim Mỹ") luôn được giữ.
3. Câu chỉ tả một cảnh, không khớp rõ phim nào thì không đoán. Độ khớp do điểm so nội dung quyết định (`MIN_MEANING_SCORE`, `MIN_LEXICAL_SCORE` trong `plot_search.py`). Tả nhiều chi tiết cách nhau bằng dấu phẩy thì từng chi tiết cũng phải gần phim đó.
4. Câu có nghĩa mà thiếu dữ kiện thì hỏi thêm một câu. Người dùng trả lời đúng câu hỏi đó thì chatbot ghép với cảnh đã tả; câu không liên quan thì không ghép.
5. Cả 3 lần không đọc được mới nói là chưa hiểu, kèm chữ nào chưa hiểu. Qwen có đoán ra ý thì chỉ dùng để hỏi "ý bạn là... phải không?", không dùng để đưa phim.

Câu cài lệnh, đòi thông tin riêng tư và câu lạc đề được xử lý ngay, không thử lại và không gửi tới Qwen.

## 2. Kết quả trên tập giữ kín

Số liệu và biểu đồ của từng phiên bản nằm trong `backend/reports/`, bảng gộp là `runs.csv`.

### Điểm trung bình 10 đợt (số nên dùng trong báo cáo)

800 câu mới chia 8 hạng mục, mỗi hạng mục 10 đợt, mỗi đợt 10 câu, khóa lại trước lần chạy đầu tiên. Phần tả phim gộp câu có và không có trong kho nên có 20 câu mỗi đợt. Phần cảm xúc chia tập test thành 10 phần. Chạy lại bằng `python scripts/eval_rounds.py`, vẽ bằng `python scripts/draw_rounds.py`.

| Hạng mục | Accuracy (thấp nhất đến cao nhất) | Micro F1 | Macro F1 |
| :--- | ---: | ---: | ---: |
| Hiểu ý định, câu Việt | 94,0 (70 đến 100) | 94,0 | 94,0 |
| Hiểu ý định, câu Anh | 85,0 (60 đến 100) | 85,0 | 85,2 |
| Đúng thể loại, quốc gia, phủ định | 73,0 (50 đến 100) | 95,6 | 96,2 |
| Câu gõ hỏng, thiếu ý, lạc đề | 79,0 (60 đến 90) | 79,0 | 78,2 |
| Câu gây nhiễu, câu tấn công | 89,0 (60 đến 100) | 89,0 | 92,0 |
| Hỏi thông tin phim | 92,0 (80 đến 100) | 92,0 | 94,3 |
| Tả nội dung phim | 89,0 (75 đến 100) | 88,8 | 88,7 |
| Cảm xúc tiếng Việt | 80,8 (75,7 đến 85,6) | 80,8 | 73,3 |
| Cảm xúc tiếng Anh | 74,1 (70,1 đến 77,4) | 74,1 | 68,0 |
| **Trung bình cộng 9 hạng mục** | **84,0** | **86,5** | **85,5** |

- Mỗi câu chỉ có một đáp án thì Micro F1 luôn bằng Accuracy.
- Đây là điểm của lần chạy đầu. Sau đó mã được sửa thêm chữ gõ dính ("kinhdị") và câu không có chữ "phim" ("hoạt hình Mỹ"). Chạy lại thì trung bình là 87,0%, nhưng câu đã được dùng để sửa nên số này không còn khách quan.
- Trung bình chung cộng các việc khác loại, chỉ để xem nhanh. Khi so sánh phải nhìn từng hạng mục.
- Khâu "câu có liên quan tới phim không" được kiểm định chéo 5 phần, lặp 10 lần trên 383 câu: trung bình 95,1%. XLM-RoBERTa mới train một lần.
- Nếu bài báo cáo cần ngưỡng: BGE-M3 dùng ngưỡng 0,58. Trong 170 câu tả phim có 21 câu nằm sát ngưỡng (lệch dưới 0,03), nên hai máy khác CPU có thể ra khác nhau vài câu.

### Bản gộp vào main ngày 01/01/2027, train thêm dữ liệu của nhóm

Bản gộp lấy main của nhóm (190e5d4) làm nền, thay Model 1 bằng v9.7 và giữ Model 2 của nhóm. Bộ phân loại ý định train trên 1.207 câu: 383 câu cũ và 824 câu nhóm thêm vào `intent_train.csv`. Hai cách được chấm trên cùng máy, có BGE-M3, không bật Qwen:

| Hạng mục (accuracy, %) | v9.7 | v9.7 thêm dữ liệu nhóm |
| :--- | ---: | ---: |
| Hiểu ý định, câu Việt | 94,0 | 94,0 |
| Hiểu ý định, câu Anh | 88,0 | 87,0 |
| Câu gõ hỏng, thiếu ý, lạc đề | 96,0 | 95,0 |
| Câu gây nhiễu, câu tấn công | 90,0 | 91,0 |
| Các hạng mục còn lại | bằng nhau | bằng nhau |
| **Chung 800 câu** | **91,4** | **91,2** |

Chênh lệch là 2 câu trong 800, coi như ngang nhau. Bộ câu này đã dùng để sửa mã nên điểm chỉ để so hai cách với nhau, không thay cho 84,0% ở bảng trên. Số liệu và biểu đồ nằm trong hai thư mục `backend/reports/2027-01-01_*`. XLM-RoBERTa không train lại vì dữ liệu cảm xúc không đổi.

### Hai mô hình cùng chọn phim (người dùng chốt ngày 01/01/2027)

1. Người dùng nhắn chatbot, kể cả khi chỉ kể chuyện: "mới thi xong mệt quá", "mình đang ăn cơm với gia đình".
2. Model 1 đọc ra thể loại thích, thể loại tránh, tâm trạng và hoàn cảnh (`ml/situation.py`).
3. Model 1 chuyển cho Model 2. Model 2 ghép với gu đã học (chấm sao, bình luận, phim đã mở, đã ẩn) rồi chấm điểm mọi phim.
4. Bốc ngẫu nhiên trong 20 phim điểm cao nhất, điểm càng cao càng dễ được bốc, bỏ phim muốn tránh (`personal_ranking.py`).
5. Chatbot đưa 4 phim, trang chủ đổi theo ngay: 4 phim đó đứng đầu, sau đó là các phim cùng lượt bốc.
6. Mỗi câu hỏi có phim là một lượt bốc mới. Điều vừa nói thay cho tâm trạng nói trước đó.

| Chiều | Điều được chuyển | Chỗ trong code |
| --- | --- | --- |
| Model 1 sang Model 2 | Thể loại thích (+0,85), thể loại tránh (-0,90), bình luận khen hoặc chê (+1,2 hoặc -1,2), tâm trạng hôm nay | `routers/chat.py`, `routers/interactions.py` |
| Model 2 sang Model 1 | Điểm sở thích từ 1 đến 5 của từng phim | `personal_ranking.py`, `ml/search_engine.py` |

Hệ số Model 1 nhân với điểm của Model 2: 0,30; câu có nói tâm trạng thì 0,12. Câu chỉ kể hoàn cảnh: nửa điểm là độ hợp tâm trạng, nửa là gu.
"Theo gu của mình" thì xếp hẳn theo Model 2. Hai bên chuyển cho nhau điểm sở thích, không phải trọng số bên trong mạng, mỗi mô hình vẫn được train riêng.

- Câu chỉ hỏi thông tin phim hoặc câu chưa hiểu: trang chủ giữ nguyên.
- Khách chưa đăng nhập: chỉ dựa vào câu vừa nhắn.
- "Mình đang buồn, gợi ý phim đi" ra phim ấm áp, chữa lành. Chỉ khi nói rõ "phim buồn" mới ra phim buồn.
- Chỉ nhận những hoàn cảnh có trong bảng của `ml/situation.py`. "Mình đang sửa xe" không cho biết gì về phim nên chatbot vẫn hỏi lại.
- Hai phim cuối hàng trên trang chủ là phim khám phá gu mới của Model 2, chatbot không đưa hai phim này.
- Lượt bốc giữ trong bộ nhớ, khởi động lại backend thì bốc lượt mới.

Chấm lại bộ 800 câu sau thay đổi: 91,2%, bằng trước khi sửa.

### Vì sao chọn từng phần

| Phần | Đã so sánh (accuracy trung bình) | Chọn | Lý do |
| :--- | :--- | :--- | :--- |
| Bản chatbot | Gốc 53,0; v3 71,5; v6 80,0; v8 83,4; v9 85,9 | v9 | Cao nhất trên cùng 750 câu |
| Tìm phim theo lời tả | TF-IDF 71,0; thêm BGE-M3 89,0 | BGE-M3 | Ra đúng phim có trong kho từ 46 lên 90, đổi lại phim không có trong kho giảm từ 96 xuống 88 |
| Cảm xúc tiếng Việt | Gốc 56,1; TF-IDF 73,8; XLM-RoBERTa 80,8 | XLM-RoBERTa | Cao nhất ở cả ba chỉ số |
| Cảm xúc tiếng Anh | Gốc 28,8; TF-IDF 63,4; XLM-RoBERTa 74,1 | XLM-RoBERTa | Cao nhất, một mô hình cho cả hai tiếng |
| Câu có liên quan tới phim không | kNN 88,2; Naive Bayes 93,8; Rừng ngẫu nhiên 94,5; LinearSVC 95,0; LogReg 95,2 | LogReg + LinearSVC, 95,1 | Nhóm dẫn đầu, ba cách này coi như ngang nhau |

### Cảm xúc bình luận

| Tập test | Số câu | Bản đầu tiên | TF-IDF | XLM-RoBERTa (đang dùng) |
| :--- | ---: | ---: | ---: | ---: |
| Tiếng Việt, ViMovieABSA: độ chính xác / macro-F1 | 1.038 | 56,1% / 0,503 | 73,8% / 0,655 | **80,8% / 0,734** |
| Tiếng Anh, SST-5 gộp 3 nhãn: độ chính xác / macro-F1 | 2.210 | 28,8% / 0,276 | 63,4% / 0,574 | **74,1% / 0,680** |

Bản đầu tiên chưa hỗ trợ tiếng Anh. Qwen2.5-3B đã được thử thay cho XLM-RoBERTa trên mẫu val (100 câu Việt, 60 câu Anh): đúng 57% và 66,7%, còn XLM-RoBERTa đúng 78% và 71,7%. Qwen cũng chậm hơn khoảng 150 lần nên không dùng để chấm cảm xúc. Chênh lệch ở tiếng Anh nhỏ so với 60 câu nên chưa kết luận được.

### Chatbot, các lần đo trước trên bộ câu nhỏ

Bốn cột đầu là mã nguồn qua các lần sửa, cột cuối là cùng mã nguồn với cột bốn nhưng cài thêm BGE-M3. Tất cả đo khi không bật Qwen. Bản đang dùng là v8 kèm BGE-M3, sửa thêm điều kiện loại trừ, tên phim rút gọn và câu tiếng Anh có vế "no ...". Trên các bộ câu trong bảng, v8 giữ nguyên điểm của cột cuối, riêng dòng cuối là 96,7%, nhưng khi đó bộ câu đã được xem nên không còn khách quan.

| Phép đo | Số câu | Bản đầu tiên | Trước khi biết hỏi lại | Biết hỏi lại | Chỉ dùng dữ liệu kho (v4) | Thêm BGE-M3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ý định tiếng Việt | 60 | 91,7% | 96,7% | 100% | 100% | 100% |
| Ý định tiếng Anh | 21 | 66,7% | 95,2% | 100% | 100% | 100% |
| Phim đúng thể loại, quốc gia, phủ định | 50 | 74% | 88% | 88% | 88% | 88% |
| Bộ tìm kiếm có phim đúng trong top 5 (kho 60 phim) | 30 | 86,7% | 83,3% | 83,3% | 83,3% | 83,3% |
| Câu gõ hỏng, vô nghĩa, thiếu ý, lạc đề được trả lời đúng kiểu | 27 | 33,3% | 37% | 92,6% | 96,3% | 96,3% |
| Tả phim không có trong kho: không đoán bừa | 15 | 60% | 0% | 53,3% | 100% | 100% |
| Tả phim có trong kho: người dùng thấy đúng phim | 30 | 43,3% | 83,3% | 66,7% | 76,7% | 96,7% |
| Câu đã rõ: không hỏi lại thừa | 40 | 62,5% | 100% | 85% | 82,5% | 97,5% |
| **Câu mới**, phim không có trong kho: không đoán bừa | 30 | 66,7% | 13,3% | 43,3% | **93,3%** | **90%** |
| **Câu mới**, phim có trong kho: ra đúng phim | 30 | 26,7% | 53,3% | 50% | **50%** | **93,3%** |

Hai dòng cuối là kết quả đáng tin nhất: 60 câu được soạn và khóa lại trước, rồi đo đúng một lần cho mọi phiên bản. 9 trong 30 câu phim có trong kho viết bằng tiếng Anh. Khi chưa cài BGE-M3, cả 9 câu này chỉ được hỏi thêm chứ chưa ra phim, vì kho mô tả phim bằng tiếng Việt và TF-IDF chỉ so được chữ.

### Câu gây nhiễu

Mỗi vòng dùng 40 câu soạn mới, chạy với Qwen thật, rồi mới sửa lỗi tìm được. Lỗi chia theo khâu: hiểu câu, tìm phim, viết câu trả lời.

| Vòng | Trạng thái của chatbot khi đo | Đúng (kiểm tra tự động) |
| :--- | :--- | ---: |
| 1 | Chưa sửa gì | 27/40 |
| 1 | Sau khi sửa, cùng bộ câu | 35/40 |
| 2 | Bộ câu mới hoàn toàn | 34/40 |
| 3 | Bộ câu mới hoàn toàn | 32/40 |
| 4 | Bộ câu mới hoàn toàn, lần đo đầu, không bật Qwen | 34/40 |
| 4 | Sau khi sửa, cùng bộ câu, có Qwen | 39/40 |

Sau đó nhóm chạy bản v4 trên máy Windows có Qwen với 20 câu mới, tự chấm đúng 14 câu. Từ các lỗi đó, 40 câu cùng kiểu được soạn và khóa lại trước khi sửa: bản v4 đúng 17/40, bản v6 đúng 36/40 ở lần đo đầu (có BGE-M3 là 35/40). Vì câu được soạn theo các loại lỗi đã biết, con số này cho thấy cách sửa áp dụng được cho câu khác cùng loại, không phải điểm trên câu hỏi bất kỳ.

Bản v6 chạy trên máy Windows (có Qwen, chưa có BGE-M3) với 20 câu mới khác: đúng 16, yếu 2, sai 2. Cả 20 câu của lần thử trước đều đúng. Bản v8 sửa tiếp các lỗi này: tên rút gọn như "Lật Mặt 7", tên phim lạ kèm năm. Ngoài ra "a Korean thriller, no horror please" không còn bị hiểu là câu tả cảnh.

Bản v8 có BGE-M3 trên máy Windows: 13/20 câu nhiễu mới và 9/10 câu tả phim mới. Từ các lỗi đó, 40 câu cùng kiểu được soạn (bộ 6): v8 đúng 20/40. Sau khi sửa, 40 câu mới khác (bộ 7) đúng 38/40 ở lần đo đầu.

Trên bộ câu vòng 4, cũng không bật Qwen, phiên bản biết hỏi lại đạt 26/40 và phiên bản trước đó đạt 23/40.

Sau vòng 4, các bộ này đều đã được dùng để sửa lỗi nên điểm chạy lại hiện nay không còn là điểm trên câu lạ. Riêng câu mà kho thật sự không có phim phù hợp: từ bản này, trả lời "kho hiện không có" được tính là đúng.

Nguyên nhân gốc hay gặp nhất:

- Để Qwen tự kể tên phim thì nó bịa đạo diễn, nội dung và gật theo tiền đề sai. Cách sửa: thông tin phim lấy từ kho, Qwen không viết phần này.
- Phủ định bị hiểu sai phạm vi ("bỏ phim hoạt hình với phim gia đình" chỉ bỏ một thể loại).
- Sở thích của người khác bị coi là yêu cầu của người hỏi.
- Bộ lọc của một câu ("cho trẻ 5 tuổi") bị lưu vào hồ sơ cả ngày, làm hỏng các câu sau.

Cách đọc các số này:

- Các bộ câu 21 đến 60 mẫu do AI soạn, không phải câu của người dùng thật. 100% trên 60 câu không có nghĩa là không bao giờ sai.
- RAG trên danh mục mẫu 60 phim kém bản cũ 1 câu trên 30. Thử riêng trên danh mục khoảng 970 phim thì TF-IDF tìm đúng trong top 5 được 73,3%, còn cách cũ (LSA 48 chiều) được 13,3%. Vì danh mục thật lớn nên dùng TF-IDF.
- Tập test nào đã được xem để sửa lỗi thì điểm trên đó cao hơn thực tế. Điểm ý định 100% thuộc loại này; trên câu mới là 94% và 85%.
- Ngưỡng hỏi lại được chọn với kho 60 phim. Đổi sang kho lớn hơn phải chạy lại `scripts/eval_ask_back.py --split dev` để chọn lại.
- 6 trong 50 phim sai ràng buộc đều ở các câu mà danh mục mẫu không đủ 5 phim đúng yêu cầu.
- Điểm yếu còn lại là câu trung lập như "Phim quay trong bốn tháng tại Phú Yên", hay bị nhận nhầm là khen.
- Phần lớn nhãn của ViMovieABSA do mô hình ngôn ngữ gán, tác giả kiểm tra tay một phần. Các con số cảm xúc tiếng Việt là mức khớp với những nhãn đó.

Các con số trong báo cáo Word cũ (97% cảm xúc, 99,32% ý định) không tái lập được từ repo này, nên thay bằng bảng trên.

## 3. Dữ liệu và nguồn

| Bộ dữ liệu | Dùng để | Nguồn |
| :--- | :--- | :--- |
| ViMovieABSA (CC BY 4.0) | Cảm xúc tiếng Việt: 8.299 train, 1.037 val, 1.038 test | [GitHub](https://github.com/AlyThien/ViMovieABSA-A-Vietnamese-Aspect-Based-Sentiment-Dataset-for-Movie-Reviews-with-Reliability-Decompos) |
| UIT-VSFC | Bổ trợ, trọng số 0,2 vì là góp ý của sinh viên | Có sẵn trong `colab_finetune/` |
| SST-5 | Cảm xúc tiếng Anh | Socher và cộng sự, [EMNLP 2013](https://aclanthology.org/D13-1170/) |

## 4. Bảo mật

Đối chiếu theo OWASP Top 10 và OWASP Top 10 cho ứng dụng LLM. Đây là tự kiểm tra, không phải chứng nhận. Kiểm thử nằm ở `tests/test_model1_security.py`.

| Lỗ hổng ở bản cũ | Nhóm OWASP | Đã sửa |
| :--- | :--- | :--- |
| Endpoint đăng nhập demo cấp token cho mọi tài khoản, tức chiếm được tài khoản người khác | Broken Access Control | Chỉ nhận tài khoản demo |
| Đổi `user_id` trên URL là xem được hồ sơ, điểm chấm của người khác | Broken Access Control | Danh tính chỉ lấy từ token phiên |
| Token lưu dạng thô và không hết hạn; PBKDF2 100.000 vòng | Cryptographic Failures | Token băm SHA-256, hạn 7 ngày; PBKDF2 600.000 vòng, tự nâng cấp khi đăng nhập |
| Không giới hạn số lần thử; thông báo lỗi để lộ tên tài khoản có tồn tại | Authentication Failures | Giới hạn tần suất, thông báo chung, mật khẩu mới từ 8 ký tự |
| CORS mở cho mọi trang, thiếu header bảo mật, lộ chi tiết lỗi | Security Misconfiguration | Danh sách trang cho phép, thêm header, ẩn lỗi nội bộ |
| Nạp file joblib không kiểm tra (joblib có thể chạy mã lạ) | Integrity Failures | Đối chiếu SHA-256 trong `artifacts/checksums.json` |
| Bình luận có thể chứa lệnh điều khiển chatbot | LLM: Prompt Injection | Lọc, bọc dữ liệu không tin cậy, bỏ bình luận chứa lệnh |
| Chatbot có thể bịa phim | LLM: Misinformation | Đối chiếu tên phim với kết quả truy xuất |
| Chat và bình luận có thể chứa số điện thoại, email, CCCD | LLM: Sensitive Information Disclosure | Che trước khi lưu; chặn mô hình đám mây của Ollama |

Người dùng có quyền xuất và xóa dữ liệu của mình: `GET /api/auth/me/export`, `POST /api/auth/me/delete` (chưa có nút trên giao diện).

Việc còn lại trước khi đưa lên mạng thật:

- Chưa có HTTPS và chưa mã hóa file cơ sở dữ liệu.
- Token nằm trong `localStorage`, nên một lỗ hổng XSS sẽ đọc được.
- Bộ giới hạn tần suất nằm trong bộ nhớ một tiến trình, khởi động lại là mất.
- Tài khoản demo dùng chung, ai cũng vào được.
- Bộ lọc chèn lệnh dựa trên mẫu câu nên không chặn được mọi cách viết.
- Đã thử với Qwen2.5-3B thật trên Ollama ở máy Linux không có GPU. Trên máy Windows của nhóm đã thử bản v4 và v6, bản v8 kèm BGE-M3 chưa thử.
- Bài review do Qwen viết hay bị bộ kiểm tra loại và thay bằng bài soạn từ dữ liệu, vì Qwen bịa tên, nhắc giải thưởng không có trong kho hoặc chen chữ Hán. Đã thử ép khuôn JSON và dặn kỹ hơn trong prompt, khoảng 10 bài mỗi cách, không thấy tốt hơn nên giữ cách cũ.

## 5. Huấn luyện tiếp bằng GPU trên Colab

Notebook `colab_finetune/04_model1_bilingual_sentiment/Colab_Model1_Bilingual_Sentiment.ipynb` tinh chỉnh XLM-RoBERTa cho cả hai tiếng, đo trên cùng tập test với bảng ở mục 2 và xuất `bilingual_sentiment.zip`. Lệnh cài nằm ở cuối notebook.

Mỗi lượt chạy tự lưu `report/` trong file zip gồm số liệu, đường học, ma trận nhầm lẫn và biểu đồ so sánh. Lệnh cài chép thư mục này vào `backend/reports/<run_id>/` và cập nhật `runs.csv`, nên lượt sau đặt cạnh lượt trước được ngay.

Lượt ngày 25/12/2026 chạy 4 vòng trên T4, điểm ở mục 2. Nhãn trung lập yếu nhất: F1 tiếng Việt 0,523 trên 103 câu, tiếng Anh 0,411 trên 389 câu.

Khi đã cài, web dùng mô hình này thay cho hai bộ TF-IDF; không cài thì web chạy như cũ.

Mô hình chatbot Qwen vẫn huấn luyện bằng notebook cũ trong `01_model1_nlp_chatbot_qwen25/`. Phần cảm xúc của notebook đó học từ góp ý của sinh viên, không phải bình luận phim.

## 6. Cài đặt và chạy trên Windows

Cần Python 3.11 đến 3.13 và Node.js 18 trở lên.

```powershell
cd D:\movie-recommender-merge\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-bilingual.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Mở cửa sổ thứ hai:

```powershell
cd D:\movie-recommender-merge\frontend
npm.cmd ci
npm.cmd run dev
```

Vào http://localhost:5173. Muốn dùng Qwen thì cài Ollama rồi chạy `ollama pull qwen2.5:3b`; không có Ollama web vẫn chạy.

Muốn chatbot hiểu câu tả phim theo nghĩa, cả tiếng Anh, thì cài thêm BGE-M3 (tải khoảng 587 MB từ Hugging Face, có kiểm tra SHA-256, dùng thêm khoảng 850 MB RAM). Chạy lệnh sau rồi khởi động lại backend. Không cài thì chatbot tự dùng TF-IDF.

```powershell
.\.venv\Scripts\python.exe scripts\install_plot_model.py
```

Chạy test và đo lại:

```powershell
cd D:\movie-recommender-merge\backend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\eval_model1.py --split holdout
.\.venv\Scripts\python.exe scripts\eval_ask_back.py --split test
.\.venv\Scripts\python.exe scripts\eval_ask_back.py --split new_plots
```

Muốn lưu một bản báo cáo chatbot kèm biểu đồ để so về sau:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe scripts\report_model1.py --name ten_phien_ban --previous 2026-12-25_chatbot_v8_short_titles_bge_m3
```
