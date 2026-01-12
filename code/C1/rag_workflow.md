# RAG 工作流程

根据 `01_langchain_example.py` 代码，RAG 系统的关键步骤总结如下：

## RAG 关键步骤

### 离线阶段（索引构建）
1. **文档加载（Document Loading）**：从文件系统加载原始文档（如 Markdown、PDF 等）
2. **文本分块（Text Chunking）**：将文档切分成适当大小的文本块
3. **向量化/嵌入（Embedding）**：使用嵌入模型将文本块转换为向量表示
4. **向量存储构建（Vector Storage Construction）**：将向量化的文档块存储到向量数据库中

### 在线阶段（查询与生成）
5. **用户查询（User Query）**：接收用户的自然语言问题
6. **检索（Retrieval）**：从向量存储中检索与查询最相关的文档片段
7. **生成（Generation）**：将检索到的上下文和用户问题组合，使用 LLM 生成最终答案

## RAG 流程图

```mermaid
flowchart TD
    %% 离线阶段 - 索引构建
    subgraph Offline ["📚 离线阶段：索引构建"]
        A[📄 文档加载<br/>UnstructuredMarkdownLoader] --> B[✂️ 文本分块<br/>RecursiveCharacterTextSplitter]
        B --> C[🎯 向量化/嵌入<br/>HuggingFaceEmbeddings<br/>BAAI/bge-small-zh-v1.5]
        C --> D[💾 向量存储构建<br/>InMemoryVectorStore<br/>添加文档向量]
    end
    
    %% 在线阶段 - 查询与生成
    subgraph Online ["🔍 在线阶段：查询与生成"]
        E[👤 用户查询<br/>自然语言问题] --> F[🔎 向量检索<br/>similarity_search<br/>检索 top-k 相关文档]
        F --> G[📝 上下文组合<br/>合并检索到的文档内容]
        G --> H[🤖 LLM 生成答案<br/>ChatDeepSeek<br/>基于上下文生成回答]
    end
    
    %% 连接离线与在线阶段
    D -.->|向量索引| F
    
    %% 提示词模板
    I[📋 提示词模板<br/>ChatPromptTemplate] -.->|提供生成指令| H
    
    %% 样式定义
    classDef offline fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef online fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef process fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    classDef storage fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    
    class A,B,C,D offline
    class E,F,G,H online
    class I process
    class D storage
```

## 详细步骤说明

### 1. 文档加载
```python
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()
```
- **功能**：从文件系统读取文档内容
- **输入**：文档文件路径
- **输出**：文档对象列表

### 2. 文本分块
```python
text_splitter = RecursiveCharacterTextSplitter()
chunks = text_splitter.split_documents(docs)
```
- **功能**：将长文档切分成较小的文本块
- **目的**：提高检索精度，避免上下文窗口限制

### 3. 向量化/嵌入
```python
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
```
- **功能**：将文本转换为高维向量表示
- **模型**：使用中文优化的嵌入模型
- **输出**：每个文本块对应的向量

### 4. 向量存储构建
```python
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(chunks)
```
- **功能**：构建可检索的向量索引
- **存储**：将文本块及其向量表示存储到向量数据库

### 5. 用户查询
```python
question = "文中举了哪些例子？"
```
- **功能**：接收用户的自然语言问题

### 6. 检索
```python
retrieved_docs = vectorstore.similarity_search(question, k=3)
```
- **功能**：基于向量相似度检索相关文档
- **方法**：计算查询向量与文档向量的相似度
- **输出**：最相关的 k 个文档片段

### 7. 生成
```python
answer = llm.invoke(prompt.format(question=question, context=docs_content))
```
- **功能**：基于检索到的上下文生成答案
- **输入**：用户问题 + 检索到的上下文
- **输出**：LLM 生成的回答

## 技术要点

1. **嵌入模型选择**：使用针对中文优化的模型（如 bge-small-zh-v1.5）可以显著提升中文场景下的检索效果
2. **分块策略**：合理设置分块大小和重叠，平衡检索精度和上下文完整性
3. **检索数量**：通过 `k` 参数控制检索的文档数量，平衡召回率和计算成本
4. **提示词设计**：清晰的提示词模板可以引导 LLM 更好地利用检索到的上下文
