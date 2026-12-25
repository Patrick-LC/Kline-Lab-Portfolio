# 數據核對與離線測試

[回到專案](../README.md) · [測試程式](../tests/test_evaluation.py)

## 可復算的歷史結果

三份 CSV 只保留封存研究 H011-R1 的統計量，沒有逐筆市場資料。下表說明各檔可以支持的結論。

| 輸入 | 可檢查內容 |
| --- | --- |
| [folds.csv](../evidence/folds.csv) | 每幣六段的訓練、校準、測試筆數，兩個期限共用起點 |
| [fold-loss.csv](../evidence/fold-loss.csv) | HAR 和 HGB 各幣、期限與分段的平均損失 |
| [loss.csv](../evidence/loss.csv) | 每幣及期限的三種模型彙總值，包括追加的 Ridge 對照 |

在根目錄執行 `python3 verify.py`。2026-12-25 以 Python 3.12 離線核對的輸出如下。

```text
H1 n=13152 HAR=0.458138 HGB=0.411290 Ridge=0.399150 loss reduction vs HAR=12.8758%
H4 n=13152 HAR=0.410389 HGB=0.393609 Ridge=0.386058 loss reduction vs HAR=5.9287%
```

Ridge 只提供每幣彙總值，可以驗算相對改善幅度。公開資料不足以重訓模型或核對每筆預測。原始分鐘資料的建庫筆數來自 H010 第二輪盤點，未納入上述程式的驗證範圍。

## 另外執行的程式測試

```bash
python3 code-examples/asof_demo.py
python3 -m unittest discover -s tests -v
```

時間對齊範例通過。五項單元測試全數通過，涵蓋晚到資料及未來事件、損失函式基本性質、非法變異數、兩個期限的結果、重複資料與樣本數出錯時的拒絕行為。
