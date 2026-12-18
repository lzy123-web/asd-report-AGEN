# Phase 5 总结报告：交互式临床评估与答辩演示平台

## 1. 核心交付模块

| 模块路径 | 功能定位 |
| --- | --- |
| [web/app.py](../web/app.py) | Streamlit 四标签页交互式临床/答辩演示工作台（新建儿童自由任务组合 + 300 Hz 实时流监测 + 4-Agent 轨迹与工作点二接入看板 + 双视图可交互溯源报告与导出） |
| [src/api/server.py](../src/api/server.py) | FastAPI REST 后端服务（`/api/health`、`/api/paradigms`、`/api/scope/preview`、`/api/demos`、`/api/analyze/upload`、`/api/report/generate`、`/api/export/html`） |
| [src/agents/html_exporter.py](../src/agents/html_exporter.py) | 自包含交互式 HTML 报告导出器：内嵌 Base64 诊断图谱、可点击 `[E-xx]`/`[Ref-xx]` 证据反查弹窗、专业/家长/双视图切换、可选工作点二可信徽章、`@media print` 浏览器一键打印导出 PDF |
| [tests/test_phase5_web.py](../tests/test_phase5_web.py) | Phase 5 自动化单元测试（HTML 导出器 + FastAPI TestClient 全接口 + Streamlit 工作台核心辅助函数） |

## 2. 预生成的自包含交互式 HTML 报告样例

以下 HTML 文件均为**零外部依赖单文件**，双击即可在任意浏览器中离线打开，支持点击任意 `[E-xx]` / `[Ref-xx]` 标签实时弹窗查看底层数值/常模区间/PubMed 文献，并可点击右上角 **“打印 / 导出 PDF”** 直接生成排版美观的 PDF 报告：

- [DEMO_HOLDOUT_TD_01_interactive.html](../outputs/phase5/DEMO_HOLDOUT_TD_01_interactive.html)（留出测试 TD 儿童）
- [DEMO_HOLDOUT_ASD_01_interactive.html](../outputs/phase5/DEMO_HOLDOUT_ASD_01_interactive.html)（留出测试 ASD 儿童）
- [DEMO_NOISY_STRESS_01_interactive.html](../outputs/phase5/DEMO_NOISY_STRESS_01_interactive.html)（高噪声/坏导压力测试案例）

## 3. 启动方式（PowerShell）

### 启动 Streamlit 交互式演示平台
```powershell
cd d:\Profession\AAA_bishe\asd_eeg_agent
C:\Users\Nick\.conda\envs\eegagent\python.exe -m streamlit run web/app.py --server.port 8501
```
启动后浏览器访问：`http://localhost:8501`

### 启动 FastAPI 后端 API 服务（含 Swagger 文档）
```powershell
cd d:\Profession\AAA_bishe\asd_eeg_agent
C:\Users\Nick\.conda\envs\eegagent\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
```
启动后接口文档：`http://127.0.0.1:8000/docs`

## 4. 与工作点二（报告可信核验）的无缝对接说明

- 工作台 Tab 3 预留了**工作点二可信核验接口槽**：
  - 默认内置确定性引用与评估边界快检预览（核查是否存在编造 `[E-xx]`/`[Ref-xx]`、越界维度及绝对化诊断措辞）。
  - 支持直接上传/挂载工作点二输出的 `VerificationResult JSON`（遵循冻结的 `src/agents/schemas.py` v1.0.0 契约），实时展示四维可信分与问题清单，并自动把可信度徽章同步渲染进导出的 HTML/PDF 报告顶部。
