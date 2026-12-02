# 金匮问渠 · SUFE Fontis

面向上海财经大学学生的校园问答智能体，基于学校及学院官方规章制度构建检索增强生成（RAG）应用。学生输入问题，系统检索官方资料并生成带来源标注的回答。

## 功能

- **官方资料问答**：知识库来自 `规章制度/` 下的 80 份官方文件（学工、本科教学、研究生教学、科研、学校财务规定、党建、出国出境等），回答严格依据资料、禁止编造。
- **来源可追溯**：每个回答附来源卡片（文件名 + 分类 + 原文片段），点击可在原文中定位并高亮引用区间，也可下载原文件。
- **混合检索**：向量语义检索（可选）+ BM25 关键词检索，按加权分数合并去重；未安装向量依赖时自动降级为 BM25。
- **流式输出**：回答逐字流式生成（SSE），交互友好。
- **多轮对话**：支持连续追问，模型结合上文理解指代（如"它需要什么材料"）。
- **分类限定检索**：侧栏点击知识库分类后，仅在该分类下检索，答案更聚焦。
- **敏感信息过滤**：入库前自动剔除含手机号、身份证号、银行卡号、明文账号密码的内容。

## 技术栈

Python 3.11+ · FastAPI · rank-bm25 + jieba · ChromaDB + sentence-transformers（可选）· OpenAI 兼容接口

## 快速开始

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # Windows（macOS/Linux: source .venv/bin/activate）
pip install -r requirements.txt
# （可选）启用向量语义检索：
# pip install -r requirements-vector.txt
cp .env.example .env          # 填入 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL

# 构建知识库索引（解析 → 分块 → 建索引）
python -m ingest.parse
python -m ingest.chunk
python -m ingest.embed_store

# 启动服务
uvicorn app.main:app --port 8000
```

浏览器打开 <http://localhost:8000>。

> 说明：`.doc` 等旧格式需先转换才能解析；扫描件（无文字层 PDF，`note="scan"`）需 OCR 后才能入库，索引时自动跳过。

## API

- `GET /api/meta` —— 知识库统计、分类列表、首页引导问题
- `POST /api/chat` —— 问答（SSE 流式，事件序列 `sources` → `delta*` → `done`）
- `GET /api/doc/{id}` —— 原文全文，`?cite=` 指定引用块号时返回高亮区间
- `GET /api/doc/{id}/download` —— 下载原始文件

## 部署（Render，原生构建，无需 Docker）

1. 将本仓库 push 到 GitHub。
2. 在 <https://render.com> 注册（GitHub 登录）→ **New → Blueprint** → 选择该仓库。
3. Render 读取根目录 `render.yaml`（Blueprint），按 `runtime: python` 原生 buildpack 构建，无需 Dockerfile。
4. 创建 Blueprint 时一起填写 `OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_MODEL=deepseek-flash` 和 DeepSeek 官方 `OPENAI_API_KEY`。已有服务在 **Service → Environment** 更新这三项，选择 **Save and deploy** 应用配置。Blueprint 为这三项设置 `sync: false`，同步时保留已有服务的值。
5. **Apply** 后自动构建：构建期执行 `render.yaml` 的 `buildCommand` 跑完整 ingest（解析 → 分块 → 建 BM25 索引），启动命令读 `$PORT` 运行 uvicorn。
6. 构建完成后访问 `https://<service-name>.onrender.com`。

> 页面提示“模型服务鉴权失败”时，请核对接口地址、模型和 API Key 是否匹配。切换到 opencode 时，使用 `https://opencode.ai/zen/go/v1`、`deepseek-v4-flash` 和 opencode API Key。

> 排查生成失败时，以 Render 运行日志中的上游错误为准：核对接口地址、模型名及密钥是否匹配，并检查部署环境的网络连通性。单凭 403/404 不能确定是地域限制，本地成功也不代表部署环境已验证通过。免费层实例无流量会休眠，首次访问有冷启动延迟。索引在构建期生成并随部署快照保留（BM25），更新 `规章制度/` 下的文档后需重新 Deploy 才会重建索引。

## 项目结构

```
backend/
  ingest/        # 离线流水线：解析、敏感过滤、分块、建索引
  app/           # FastAPI：/api/chat（SSE）、/api/meta、/api/doc
  data/          # 生成产物（gitignore）
  tests/         # pytest 测试
frontend/        # 单页 Web 界面（index.html）
规章制度/        # 知识源（上海财经大学官方文件，按分类子目录组织）
```
