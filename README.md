# cpa-mistral-compat (v0.3.6)

CLIProxyAPI (CPA) 专用 Mistral **协议格式（Wire-Format）**双向兼容与官方 Vibe 客户端模拟插件，面向**零配置开箱即用**设计。

## 快速上手（开箱即用）
1. 将对应架构的 `.so` 放到 CPA 插件目录并重载：
   - ARM64：`<CPA>/plugins/linux/arm64/cpa-mistral-compat.so`
   - AMD64：`<CPA>/plugins/linux/amd64/cpa-mistral-compat.so`
2. **无需填写任何插件配置**：凡是 `base-url` 指向 `*.mistral.ai` 或渠道名包含 `mistral` / `la-plateforme` 的渠道都会自动识别并启用全部兼容与 Vibe 模拟能力；非 Mistral 渠道按凭证严格隔离，零改动放行。
3. **推荐 CPA 渠道配置**：`prompt_cache_key` 交由 CPA 宿主原生 `support-prompt-cache-key` 管理（插件不注入、不改写 `prompt_cache_key`），插件负责 Mistral 协议兼容与官方 Vibe 请求体；如需上游同时收到 `X-Affinity` 路由亲和头，可加一行 `headers`：
   ```yaml
   openai-compatibility:
     - name: mistral
       base-url: https://api.mistral.ai/v1
       support-prompt-cache-key: true
       headers:
         x-affinity: "$X-Affinity"
   ```

## 配置说明

### 面板配置（仅 3 项，默认即最佳）
| 配置项 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `emulate_vibe_client` | `boolean` | `true` | 总开关。开启时自动伪装官方 Vibe `User-Agent`、补齐完整 Vibe `metadata`（含 `call_source: "vibe_code"` 与动态 `call_type`/`message_id`）、写入无前缀 36 位 UUID `X-Affinity` 头，并在存在工具时默认 `parallel_tool_calls: true`（`prompt_cache_key` 交由 CPA 宿主管理，插件仅对超长 >64 字符的键做 36 位确定性哈希防 422）。关闭后彻底退回纯 Mistral 协议格式兼容，不注入任何 Vibe 字段。 |
| `vibe_version` | `string` | `"3.1.5"` | 模拟的官方 Vibe 版本号，同步应用于 `User-Agent` 和 `metadata` 版本字段（留空回退默认；禁止包含空白或控制字符）。 |
| `providers` | `array` | `[]` | 额外按 Mistral 处理的自定义渠道名。仅当使用非 `*.mistral.ai` 自建反代域名且渠道名不含 `mistral` / `la-plateforme` 时需要填写。 |

### 高级 YAML 配置（面板隐藏，保持向后兼容）
普通用户无需配置；如有特殊需求可在 CPA `plugins.configs.cpa-mistral-compat` YAML 中覆盖：
- `extra_body`（`object`，默认为空）：按需合并到 Mistral 请求体的额外 JSON 字段（只补缺失项，支持 `${sessionId}` 展开；在 `emulate_vibe_client: true` 下配置 `extra_body.metadata` 可覆盖内置 Vibe 默认值）。
- `normalize_tool_call_ids`（`boolean`，默认 `true`）：将 `tool_call_id` 稳定哈希为 9 位 `[A-Za-z0-9]` 防 422。
- `convert_thinking_history`（`boolean`，默认 `true`）：将历史 `assistant` 思考内容转为 Mistral 原生 `thinking` 块回传（非推理模型自动剥离）。
- `models`（`array`，默认内置 11 条 Mistral 模型通配符兜底）：仅旧版 CPA 未传凭证信息时生效，YAML 可追加自定义模型通配符。
- `enabled`（`boolean`，默认 `true`）、`max_request_bytes`（`int`，默认 64 MiB，上限 256 MiB）。

## 职责范围
1. **响应侧 Thinking 数组拆解与非标准字段清洗（`response.normalize_before`，流式 SSE + 非流式 JSON）**：
   - 仅处理 `FromFormat == "openai"` 的上游响应；对于非 Mistral 模型，保留纯文本数组 `[{"type":"text",...}]` 原样透传，仅在包含 Mistral 专属 `thinking` 块或确认为 Mistral 目标时拆解展平；
   - 将 Mistral 返回的多态数组 `content: [{"type":"thinking",...}, {"type":"text",...}]` 还原为标准 OpenAI 的 `reasoning_content` + 纯字符串 `content`（非流式仅有 `thinking` 且存在非空 `tool_calls` 时设 `content: null`），将 `finish_reason: "model_length"` 转为 `"length"`，剥离非标准 `choices[].response_error`，并在全链路保持 `SetEscapeHTML(false)` 原字符输出；
   - 采用头尾切片快路径跳过大体积请求体解码 + 零分配字节扫描与预编码空信封，无关流量微秒级跳过；兼容 Chat / Responses / Claude / Gemini 所有下游转换。
2. **请求侧字段映射与 `422 extra_forbidden` 清洗**：
   - `seed` -> `random_seed`；O(1) 剥离非 Mistral Chat 协议字段（`store`、`user`、`verbosity`、`reasoning`、`options`、非 tool 消息上的 `name`、content 块上的 `cache_control` 等）；
   - 清除严格字段上的 `null`（`response_format`、`parallel_tool_calls`、`tool_choice`、`tools`、`service_tier`、`max_tokens`、`max_completion_tokens`），解决 `max_tokens`/`max_completion_tokens` 互斥；移除空 `tools: []` 及其孤立 `tool_choice`；仅保留 `stream_options.include_usage`。
3. **请求侧角色、历史思考、工具 ID 与 Schema 格式转换**：
   - `role: "developer"` -> `role: "system"`，`input_text` / `output_text` -> `text`；
   - 历史 `assistant` 消息中的 `reasoning_content` / `reasoning` / `reasoning_details` -> 对推理模型转换为 Mistral 原生 `{"type":"thinking","closed":true,...}` 内容块回传（自动忽略 `[reasoning unavailable]` 占位符；切换到 `codestral` / `mistral-large-2512` / `ministral` / `voxtral` 等非推理模型时自动剥离历史 thinking 块防止 400 `code:3051`）；
   - `tool_call_id` 确定性哈希归一化为 9 位字母数字 `[A-Za-z0-9]{9}`；
   - 修正 `assistant.prefix` 约束；
   - 递归将 Gemini 工具参数及 `response_format.json_schema.schema` 中的全大写类型（`OBJECT`/`STRING` 等）及 `nullable` 规范化为标准 JSON Schema（同时清除 `strict: null`）；
   - 将跨协议附件 `type: "file"` 转换为 Mistral 原生 `type: "document_url"` 或 `type: "image_url"`（含裸 base64 自动补 `data:<mime>;base64,`）；对齐官方 Vibe 的多模态预算保护：纯文本模型（`zai-glm-5-2`/`zai-glm-5-3` 等非视觉 GLM-5、`codestral*`、`voxtral*`）自动将历史/输入图片替换为 `[Image]`，支持图片的模型（`zai-glm-5-4`/`glm-5.4`、`mistral-large-4*`、`*deepseek*` 等）原样保留图片，8 图上限模型（`mistral-small*`、`mistral-medium*`、`magistral-*`、`mistral-vibe-*`、`mistral-large-2512`、`zai-glm-5-3-flash` 等）自动保留最近 8 张图片并将更早图片替换为提示文本。
4. **基于选中凭证的精准隔离（不与其他渠道打架）**：
   - 通过 `host.auth.list` + `host.auth.models`（并发单飞互斥刷新）识别 Mistral 凭证的 `id` / `auth_index`，并在 `request.intercept_after` 校验宿主传入的 `selected_auth_id` / `selected_auth_index`（`before` 阶段保持 `omit_body_before: true` 零拷贝）。非 Mistral 凭证（如 `cline-pass` 等）的请求哪怕模型名或别名完全相同也会零改动直接放行。
5. **不支持的推理档位自动使用上游默认值**：
   - 对已知受限模型，仅删除其不支持的 `reasoning_effort`（包含不应直接发往 Mistral 的 `auto`）与非推理模型的 `prompt_mode`，让上游按模型默认档位推理；当请求同时携带 `reasoning_effort` 与 `prompt_mode` 时按 Mistral 协议互斥规则移除 `prompt_mode`（未知模型仅传 `reasoning_effort` 或仅传 `prompt_mode` 时原样保留，绝不映射成其他档位）。
6. **官方 Mistral Vibe 客户端行为模拟（`emulate_vibe_client` / `vibe_version`）**：
   - **官方 `User-Agent` 伪装**：在 `request.intercept_after` 命中 Mistral 凭证（含同协议与跨协议）时，自动将出站 `User-Agent` 设为 `mistral-client-python/Mistral-Vibe/<vibe_version>`（默认 `3.1.5`；真实官方 Vibe 客户端 UA 原样保留，CPA 渠道 `headers.User-Agent` 仍可覆写）；
   - **完整官方 `metadata` 画像与泄露清洗**：自动补全 `call_source: "vibe_code"`、`host_kind: "local"`、`agent_entrypoint: "cli"`、`client_name: "vibe_rs"`、`agent_version`/`client_version`/`version`、`os`/`arch`/`os_version`、`session_id`、`parent_session_id`（分叉会话时）；按对话末尾角色动态判定 `call_type`（用户提问首轮 `main_call`，工具续轮 `secondary_call`）并按当前用户轮次生成稳定 `message_id` UUID；自动清理非 Vibe 泄露字段（如 Claude Code 的 `metadata.user_id`）以及会触发 422 的空值/`null`；
   - **工具调用默认行为**：存在非空 `tools` 且未显式指定 `parallel_tool_calls` 时，自动按官方 Vibe 习惯补上 `parallel_tool_calls: true`；
   - **统一会话 ID 与 `X-Affinity`（`prompt_cache_key` 由宿主管理）**：按与 CPA 宿主一致的优先级（`X-Claude-Code-Session-Id` → Claude `metadata.user_id` → 通用会话头含 `X-Session-Affinity`/`X-Client-Request-Id` 等 → 请求体 `session_id`/`sessionId`/`metadata.session_id`/`prompt_cache_key`/`conversation` → CPA 宿主元数据 → 会话内容根 UUID）自动解析会话 ID，并统一归一化为 36 位 Vibe UUID 写入 `metadata.session_id` 与 `X-Affinity` 头；插件不自动注入、不改写正常长度（≤64 字符）的 `prompt_cache_key`，统一交由 CPA 宿主渠道的 `support-prompt-cache-key` 管理（仅对超长 >64 字符的 `prompt_cache_key` 做确定性 36 位哈希截断防 422）；
   - 非 Mistral 渠道在 `intercept_after` 跳过 Base64 请求体解码，大上下文消息走单条零分配快路径；面板全部配置项提供中英双语通俗说明。
7. **C ABI 安全与无锁配置热重载**：
   - 所有 C 导出入口均有 `defer recover()` 捕获 panic，限制请求体上限并使用原子读写的宿主回调表与带 `NULL` 检查的 `cpa_copy_out`；
   - 配置通过 `atomic.Pointer` 无锁读取，非法 YAML 或非法字段值在 `plugin.reconfigure` 时返回 `invalid_config` 并保留原配置，空配置重置为默认值。

## 推理档位支持矩阵（已知受限模型）
| 模型族 | 保留的档位 | 其他值（含 `auto`） |
|---|---|---|
| `*deepseek*` | `none`、`low`、`high`、`xhigh`、`max` | 剥离 `reasoning_effort`（使用上游默认） |
| `*glm-5?2*`（`zai-glm-5-2`、`glm-5-2`、`glm-5.2`） | `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max` | 剥离 `reasoning_effort`（使用上游默认） |
| `*glm-5?4*` / `*glm-5?3*` / `*zai-glm*` / `*glm-5*`（`zai-glm-5-4`、`zai-glm-5-3`、`zai-glm-5-3-flash`、`zai-glm-5`、`zai-glm-latest`、`glm-5-latest`） | `low`、`high`、`max` | 剥离 `reasoning_effort`（使用上游默认） |
| `mistral-large-4*`、`mistral-large-latest` | `low`、`medium`、`high` | 剥离 `reasoning_effort`（使用上游默认） |
| `mistral-small-2603*`、`mistral-small-4*`、`mistral-small-latest`、`mistral-medium*`、`magistral-*`、`mistral-vibe-*` | `none`、`high` | 剥离 `reasoning_effort`（使用上游默认） |
| `mistral-large*`（旧版 `2407`/`2411`/`2512`）、`codestral*`、`ministral*`、`mistral-code*`、`voxtral*` | *（不支持）* | 剥离 `reasoning_effort` |
| 其他未知模型 | 原样透传 | 原样透传 |

> **关于 CPA `model(effort)` 思考后缀：** CPA 宿主会在插件拦截与翻译之后执行 `ApplyRequestThinkingDoc` 解析 `model(medium)` 后缀；若对受限 Mistral 模型使用括号后缀语法，请在 CPA `config.yaml` 对应模型下同时声明 `thinking.levels`。

## 构建与部署路径
- 测试与编译：`make test`、`make build-amd64`、`make build-arm64`（交叉编译可通过 `CC_ARM64` 指定交叉编译器，默认自动探测 `aarch64-linux-gnu-gcc`）。
- ARM64 容器：`<CPA>/plugins/linux/arm64/cpa-mistral-compat.so`
- AMD64 容器：`<CPA>/plugins/linux/amd64/cpa-mistral-compat.so`
