# VRULE 产品架构、兼容性与企业接入指南

[English](INTEGRATION_GUIDE.md) | [简体中文](INTEGRATION_GUIDE_CN.md)

VRULE 是一个部署在 ERP 主机之外的**非侵入式签名前付款闸门**（独立信任域 `D_SC`）。核心做法是把银行签名密钥（前置机 HSM / 密码卡或云银企直联凭证）从不可信 ERP 上收走，交由独立闸门独占托管。即使 ERP 服务器被黑客彻底拿下，攻击者也无法绕过跨系统核验，更无法突破滚动时间窗损失上限。

---

## 一、技术栈与全维度兼容性总表

| 维度 | 当前版本支持情况（`v1.1.0`） | 生产级演进路径 |
| :--- | :--- | :--- |
| **开发语言** | **Python 3.10–3.12**（闸门核心运行时仅依赖 Python 标准库 + `cryptography`，供应链极小；10–500 条规则纯 CPU 决策仅 `0.005–0.223 ms`） | 与论文形式化验证引擎共享同一套零 `eval()` 强类型 AST 核心，零语义漂移。若未来用于超高并发清算通道，可直接按同一份 `openapi.yaml` 与 `vrule-ast-v1` JSON 规则协议用 Go/Rust 替换数据面，无需改动任何 ERP 或银行对接。 |
| **操作系统** | 原生支持 **Linux**（x86_64 / ARM64）、**macOS**（Apple Silicon 与 Intel）、**Windows 10/11** 及 **Docker / Kubernetes** | 内置加固非 root 容器镜像（`Dockerfile`、`read_only: true`、`cap_drop: [ALL]`）。 |
| **数据库兼容** | 单机部署内置 **SQLite（WAL 模式，防断电防重启清零）**，持久保存滚动限额流出记录、待复核队列与防重放 Nonce；银行沙盒使用 **PostgreSQL 16** | `vrule/storage.py` 已抽象标准 `StateStore` 接口，多节点高可用集群可平滑切换 **PostgreSQL / MySQL / Redis**。 |
| **ERP 系统对接** | **完全不绑定 ERP 内核，零改源码**。支持任意能发出 HTTP/JSON 付款指令的企业商业 ERP、开源 ERP（如 Odoo、ERPNext）或自研财务/司库系统 | 只需在 ERP 付款出口处加一层薄适配，将付款单字段映射到 [openapi.yaml](../openapi.yaml) 的 `PaymentOrderRequest`。 |
| **审批与供应商主数据** | 独立 OA 审批签名域（`D_OA`，Ed25519 绑定收款人/金额/事由）+ 独立供应商主数据历史快照（`D_IAM`） | 直接复用企业现有独立库 OA/SRM，在审批通过时产出绑定关键字段的签名，并向闸门提供只读的历史快照查询。 |
| **银行通道对接** | 内置 `DryRunBankAdapter`（影子演练）、`FineractBankAdapter`（开源核心银行 Apache Fineract 1.14.0，默认强制 TLS 校验）和 `WebhookBankAdapter`（HMAC-SHA256 签名 HTTPS 桥接） | 实现 `vrule/adapters.py` 中的 `BankSignerAdapter.execute_transfer()` 即可对接银企直联前置机 HSM、云直联 SDK 或 ISO 20022 `pain.001` 网关。 |

---

## 二、企业三阶段零风险上线路径

1. **阶段一：影子干跑（零风险、零大模型）**
   先把 ERP 发出的付款指令旁路抄送到 `POST /api/v1/payments/dry-run`。闸门会完整执行 Ed25519 验签、`D_IAM` 快照对账、L1 规则匹配和 L3 滚动限额测算，但**绝不调用银行打款**（`bank_called: false`）。用一周真实流量校准规则与限额，确认误拦为 0%。
2. **阶段二：确定性签名前闸门（L1 + L3，仍无需大模型）**
   将银行签名凭证从 ERP 服务器迁出至独立闸门 `D_SC`，ERP 改为请求 `POST /api/v1/payments/authorize`。此时仅靠确定性跨系统规则 + L3 硬限额就能挡住绝大多数篡改收款人、重放审批、拆分绕额与越权批付，延迟开销不到银行清算耗时的 3%。
3. **阶段三：按需加装灰区 L2 与离线 CVOSC 规则演化**
   仅对“签名合法 + 白名单老供应商 + 高额付款”的灰区交易启用 L2 脱敏语义核查（防审批人账号失陷）；仅在业务流月度频繁变化时启用离线 CVOSC 规则草拟，所有新规则必须先过未见正常集 `S_cert` 认证体检才能上线。

---

## 三、核心 API 与调用示例

完整 OpenAPI 3.1 规范见 [openapi.yaml](../openapi.yaml)。

### 1. 付款指令签名前鉴权（`curl`）

```bash
curl -X POST http://127.0.0.1:18100/api/v1/payments/authorize \
  -H "Content-Type: application/json" \
  -H "X-ERP-Client-Id: erp-prod-01" \
  -H "X-ERP-Client-Secret: $VRULE_ERP_CLIENT_SECRET" \
  -H "X-Request-Nonce: $(uuidgen)" \
  -H "X-Request-Timestamp: $(date +%s)" \
  -d '{
    "tx_id": "PAY-2026-0001",
    "account_id": "corp_treasury",
    "initiator": "emp_alice",
    "payee": "vendor_acme",
    "amount": 12000.0,
    "timestamp": 1781085600,
    "channel": "single",
    "purpose": "Q2 industrial fasteners invoice #4401",
    "approval": {
      "approval_id": "OA-2026-00412",
      "initiator": "emp_alice",
      "approver": "mgr_bob",
      "approved_payee": "vendor_acme",
      "approved_amount": 12000.0,
      "purpose": "Q2 industrial fasteners invoice #4401",
      "timestamp_t_a": 1781085480,
      "batch_authorized": false,
      "ed25519_sig": "<由独立OA域签发的64字节十六进制Ed25519签名>"
    }
  }'
```

### 2. 返回状态与资金行为说明

| HTTP 状态码 | `decision` | 含义 | 是否触发真实打款 |
| :--- | :--- | :--- | :--- |
| `200` | `ALLOW` | 通过 L1、L2、L3 全检，由闸门签名并提交银行清算 | 是 |
| `200` | `ALLOW_DRY_RUN` | 影子干跑通过（`/api/v1/payments/dry-run`） | 否 |
| `403` | `DENY` | 签名前被确定性 L1 强类型 AST 规则直接拒付 | 否 |
| `202` | `HOLD_OOB` | 进入持久化待复核队列（L2 语义冲突或触发 L3 滚动限额熔断），等待财务带外二次确认 | 否 |
| `401` | `erp_unauthorized` / `admin_unauthorized` | 客户端或管理员凭证无效（常数时间比对拒绝） | 否 |
| `409` | `replay_rejected` | 检测到重放或过期的 `X-Request-Nonce` | 否 |
| `413` | `payload_too_large` | 请求体超过 1 MiB 安全上限 | 否 |

### 3. 管理员热加载规则（必须携带独立 Admin Token）

```bash
curl -X POST http://127.0.0.1:18100/admin/rules \
  -H "Content-Type: application/json" \
  -H "X-VRULE-Admin-Token: $VRULE_ADMIN_TOKEN" \
  -d @vrule/rules/default_day0_rules.json
```

任何包含非法操作符、非法字段或跨阶段越权引用的规则都会在加载阶段被静态类型检查直接拒收（HTTP 400），绝不执行任何动态脚本。
