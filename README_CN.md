# VRULE：面向企业自动化付款的签名前跨信任域安全闸门

<p align="center">
  <a href="https://github.com/estigeralynhbettin-eng/vrule-artifact/actions/workflows/ci.yml"><img src="https://github.com/estigeralynhbettin-eng/vrule-artifact/actions/workflows/ci.yml/badge.svg" alt="CI &amp; Security"></a>
  <a href="https://estigeralynhbettin-eng.github.io/vrule-artifact/?lang=zh"><img src="https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E4%BA%A4%E4%BA%92%E6%BC%94%E7%A4%BA-GitHub%20Pages-1E3A5F" alt="在线交互演示"></a>
  <a href="https://colab.research.google.com/github/estigeralynhbettin-eng/vrule-artifact/blob/main/VRULE_OneClick_Verification.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="openapi.yaml"><img src="https://img.shields.io/badge/OpenAPI-3.1-2A7B76" alt="OpenAPI 3.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B76.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> &nbsp;&bull;&nbsp;
  <a href="https://estigeralynhbettin-eng.github.io/vrule-artifact/?lang=zh">免下载在线演示</a> &nbsp;&bull;&nbsp;
  <a href="docs/INTEGRATION_GUIDE_CN.md">企业接入指南</a> &nbsp;&bull;&nbsp;
  <a href="openapi.yaml">OpenAPI 接口文档</a> &nbsp;&bull;&nbsp;
  <a href="SECURITY.md">安全与供应链说明</a>
</p>

---

## 一句话看懂 VRULE 是什么

在企业自动化银企直联付款里，银行签名凭证（前置机密码卡 / HSM / 云直联 API 密钥）往往放在 ERP 主机内部或同网段。一旦黑客通过漏洞攻陷 ERP 服务器，就能直接绕过 ERP 内部审批，篡改收款账号、拆分金额或批量盗转资金。

**VRULE 的解法非常直接：把银行签名权从不可信的 ERP 里收走，放到独立部署的“签名前付款闸门（`D_SC`）”中。** 每一笔付款指令在真正签名打款前，必须依次通过三道防线：

1. **L1 亚毫秒级跨系统硬规则（`0.005–0.223 ms`）**：用独立 OA 域（`D_OA`）的 Ed25519 公钥验签、核对审批时刻的独立供应商主数据历史快照（`D_IAM`），并执行**零 `eval()` 的强类型 AST 规则**。改收款人、重放审批、自批自付、拆分超额全在签名前直接拦死。
2. **L2 按需灰区语义核查（可选）**：只对“签名合法 + 白名单老供应商 + 高额付款”（例如审批人账号失陷）做脱敏事由核查，发现事由与供应商主营业务明显冲突就转入人工带外复核，不拖慢正常付款。
3. **L3 纯代码滚动时间窗损失上限（命题 1 硬兜底）**：用持久化 SQLite WAL 记录滚动流出总额（`<= C_cap`）。哪怕 L1 和 L2 全部失效（0% 召回率）或大模型服务彻底宕机，自动放行资金也绝不可能突破硬上限。

旁路离线的 **CVOSC（反例验证规则演化）** 负责在业务月度漂移时起草新规则，所有新规则必须先在未见过的干净正常流水集（`S_cert`）上通过统计认证体检才能上线，从根上挡住标签投毒和误拦崩溃。

<p align="center">
  <img src="docs/figures/fig_p5_0_architecture_v6_en.png" alt="VRULE 五域签名前付款闸门架构" width="92%">
</p>

---

## 10 秒体验（免下载点开即玩，或一条命令本地实跑）

| 体验方式 | 环境要求 | 一键入口 / 指令 | 你能直接看到什么 |
| :--- | :--- | :--- | :--- |
| **1. 免下载浏览器实时 Demo** | 无需任何安装（点开即用） | [打开中文在线演示](https://estigeralynhbettin-eng.github.io/vrule-artifact/?lang=zh) | 交互式 L1/L2/L3 实时拦截演练（含真实公开 BPIC 2019 发票漂移案例 + 实时 REST JSON 请求/返回预览）、40 笔真实开源银行 Apache Fineract 1.14.0 账本回放、35 项论文指标审计 |
| **2. 本地一条命令实跑完整 HTTP 闸门** | Python 3.10+ 与 `cryptography` | `python3 -X utf8 -m vrule demo` | 本地拉起加固 HTTP 付款闸门 + SQLite WAL 持久化，连续发出 6 类真实攻防/漂移/宕机请求，亲眼看到攻击者到手 `$0.00` 且账本守恒 `Δ=0.00` |
| **3. 任意随机种子现场生成实测** | Python 3.10+ 与 `cryptography` | `python3 -X utf8 run_live_demo.py --seed 999` | 零外部 API Key、零 Docker，随便换 `--seed` 1 秒现场生成 8 波企业付款流并跑完真实 Ed25519 验签 + AST 规则 + Clopper-Pearson 认证 + 200 次命题 1 突发模糊测试 |
| **4. 论文全量复现与完整性核验** | 仅需 Python 3 标准库（零 `pip`！） | `python3 -X utf8 verify_all.py` | 自动检查零 `eval()`、`SHA256SUMS.txt` 全量哈希、35/35 论文核心指标、40 笔 Fineract 原始流水重算与真实引擎演练（或双击 `verify_windows.bat` / `verify_mac.command`） |
| **5. Docker 一条命令部署上线** | Docker | `docker compose up --build -d` | 非 root 只读安全容器，自带持久化限额卷，监听 `127.0.0.1:18100` |

---

## 产品规格、兼容性与接口一览

| 维度 | 当前版本（`v1.1.0`）说明 | 关键特性 |
| :--- | :--- | :--- |
| **开发语言** | **Python 3.10–3.12** | **极简供应链**：闸门生产运行时仅依赖 Python 标准库 + `cryptography`（1 个外部包），纯 CPU L1 规则耗时 `0.005–0.223 ms`（10–500 条规则），与论文形式化验证引擎同源零分叉。高并发清算场景可按同一 `openapi.yaml` 与 JSON AST 规范无缝替换为 Go/Rust 数据面。 |
| **操作系统兼容** | **Linux / macOS（Apple Silicon & Intel）/ Windows / Docker & K8s** | GitHub Actions 在三大系统上持续自动测试并挂绿标。 |
| **数据库兼容** | 单机内置 **SQLite（WAL 模式，防重启清零）**；银行沙盒使用 **PostgreSQL 16** | 已抽象 `StateStore` 存储接口（`vrule/storage.py`），多节点高可用集群可平滑接入 PostgreSQL / MySQL / Redis。 |
| **ERP 系统对接** | **零侵入、不绑定任何 ERP 内核** | 只要 ERP、司库或自研财务系统能通过 HTTPS 发送 JSON 付款指令（包括各类商业 ERP、开源 Odoo / ERPNext 或自研系统），加一层薄字段映射即可对接，支持先跑 `dry-run` 影子模式零风险灰度上线。 |
| **银行通道对接** | 内置 `dry_run`（影子模式）、`fineract`（开源核心银行 Apache Fineract 1.14.0）、`webhook`（HMAC-SHA256 签名 HTTPS） | 实现 `vrule/adapters.py` 中的 `BankSignerAdapter` 即可对接银企直联前置机 HSM、密码卡或云银行 API。 |
| **API 接口规范** | 完整 **OpenAPI 3.1** 契约见 [openapi.yaml](openapi.yaml) | 核心接口：`POST /api/v1/payments/authorize`（正式签名前鉴权）与 `POST /api/v1/payments/dry-run`（影子演练不打款）。 |

### 一行安装与启动

```bash
pip install -e .                                      # 极简安装（核心闸门仅拉取 cryptography）
vrule demo                                            # 一条命令看本地实时 HTTP 攻防演示
vrule serve --dev-sandbox --state-db ./vrule_dev.db   # 启动本地沙盒闸门服务
vrule audit-rules vrule/rules/default_day0_rules.json # 静态体检 JSON 规则集（零 eval）
```

完整的 `curl` / Python / Go / Java 调用示例与企业三阶段灰度上线指南，请直接查看 **[企业接入指南](docs/INTEGRATION_GUIDE_CN.md)**。

---

## 安全设计与供应链保障

完整漏洞披露与安全基线见 [SECURITY.md](SECURITY.md)：

- **杜绝规则代码注入**：所有 L1 规则均解析为有界强类型 AST（最大深度 4、单规则最多 8 原子），静态审计确认核心引擎与产品包 **0 处 `eval()` / `exec()` / `compile()`**。
- **管理接口默认闭环鉴权**：所有 `/admin/*` 与待复核队列接口强制校验 `X-VRULE-Admin-Token` / Bearer Token，且全部密钥比对均采用常数时间 `hmac.compare_digest()` 防时序侧信道。
- **防 DoS、防重放与防重启绕过**：强制 1 MiB 请求体上限（HTTP 413）、支持 `X-Request-Nonce` + `X-Request-Timestamp` 防重放（HTTP 409）、默认强制开启下游银行 TLS 证书校验、SQLite WAL 持久化保证重启不清空 `C_cap` 滚动流出。
- **自动化供应链安全门禁**：提供锁定版本文件 `requirements-lock.txt`；GitHub Actions 每次提交自动运行全平台测试、`bandit` 静态安全扫描、`pip-audit` 已知漏洞审计并产出 CycloneDX SBOM。

---

## 论文 V6 术语与代码 / JSON 标识对照表

本仓库同时作为学术论文 *VRULE*（投稿 *Journal of Information Security and Applications*）的完整复现制品。为保持原始冻结实验结果的可追溯性，历史 JSON 键名保持原样，对照关系如下：

| 论文 V6 术语 | 代码 / 冻结 JSON 标识 | 说明 |
| :--- | :--- | :--- |
| **L1（签名前确定性规则层）** | `L0_PRE_L1` / `l0_attack_offload` | 亚毫秒级跨信任域强类型 AST 规则 |
| **L2（灰区语义核查层）** | `L1` / `l1_sys1` / `l1_outage` | 高额模糊付款的可选语义审查 |
| **L3（纯代码滚动限额层）** | `CB` / `tiered_4d` / `C_cap` | 不依赖检测器的时间窗损失硬上限（命题 1） |
| **CVOSC（离线反例验证规则编译）** | `L2` / `A8` / `A8_tiered_4d` | 经未见正常集 `S_cert` 认证体检的规则演化 |
| **付款指令（Payment Order）** | `transfer` / `payment` / `eval_waves` | ERP 域发出的自动化对公付款指令 |
| **独立签名前付款闸门（`D_SC`）** | `vrule/server.py` 与 `phase5_clean/infra/sidecar_gateway.py` | 独占银行签名凭证的独立防护域 |

## 开源许可与引用

仓库不含任何企业私有真实交易数据、真实私钥或 API 凭证，所有账本回放均使用模拟测试金额。公开真实发票基准引用 4TU.ResearchData 公开数据集 BPIC 2019（CC BY 4.0）。本项目采用 **[MIT 开源协议](LICENSE)** 免费开放，欢迎使用与引用（机读引用元数据见 [CITATION.cff](CITATION.cff) 与 [.zenodo.json](.zenodo.json)）。
