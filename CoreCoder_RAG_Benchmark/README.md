# CoreCoder RAG Benchmark

本数据包包含4个知识库、24份文档和108条评测问题。

## 使用顺序

1. 启动CoreCoder后端。
2. 在本目录运行 `python upload_benchmark.py`，自动创建知识库并上传全部文档。
3. 运行 `python evaluate_recall.py`，自动计算Hit@1、Hit@3、Hit@5和MRR。
4. no_answer用例用于检查跨知识库污染和无答案行为，不计入普通召回指标。

## 数据分布

- 01_airline：航空业务规则，6份文档。
- 02_engineering：企业研发规范，6份文档。
- 03_code：多语言代码实现，6份文档。
- 04_hr：人事行政制度，6份文档。

PDF和DOCX使用英文规则，Markdown、TXT和代码文件包含中文内容，可用于测试跨语言Embedding。
