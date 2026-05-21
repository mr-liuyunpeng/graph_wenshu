# 前端卡片重复内容问题分析报告

## 项目概述
**Datalk** 是一款基于 LLM + 知识图谱的智能数据查询产品，通过自然语言提问自动生成SQL查询并返回结果。

核心功能：
- **配置中心**：管理 LLM API、数据库连接、Neo4j知识图谱
- **知识管理**：定义业务指标、管理SQL示例(Few-shot)
- **对话应用**：自然语言→知识检索→SQL方案→执行→结果表格→可视化（SSE流式）
- **用户画像**：统计查询偏好、满意度
- **登录认证**：JWT 用户隔离

## 问题现象
**前端展示的"PLAN"卡片内容出现两遍重复**

示例：用户提问后，收到的思考过程包含重复内容：
```
PLAN
根据用户问题，我需要找出以下核心信息：
...

PLAN
根据用户问题，我需要找出以下核心信息：
...
```

## 问题根源分析

### 1. **后端SSE流式处理逻辑** （`chat_routes.py` 第300-360行）

后端在处理流式事件时分为三层处理：

#### 第一层：思考过程识别（第328-334行）
```python
# 检测标记开始的思考过程
if part.text and any(part.text.strip().startswith(m) for m in ('/*PLANNING', '/*ACTION', '/*REASONING')):
    thinking_accumulated += part.text
    yield _sse({'type': 'thinking', 'content': part.text})
    continue  # ✓ 应该跳过后续处理
```

#### 第二层：普通文本处理（第340-360行）
```python
# 普通文本处理
if hasattr(part, 'text') and part.text:
    text = part.text
    text, plan_started = _split_final_answer(author, text, marker_buf, plan_text_started)
    
    # 关键处理：检测SQLPlanGenerator的plan内容
    if author == 'SQLPlanGenerator' and plan_text_started.get(author):
        yield _sse({'type': 'sql_plan', 'content': chunk})  # 作为sql_plan发送
    else:
        thinking_accumulated += chunk
        yield _sse({'type': 'thinking', 'content': chunk})  # 作为thinking再发送一次
```

#### **第三层：最终状态处理（第365-390行）**
```python
# Agent完成后提取最终状态
final_state = final_session.state if final_session else {}
sql = final_state.get("sql", "")
query_result = final_state.get("query_result", "")
plot_metadata = final_state.get("plot_metadata", "")

# 虽然最后只保存sql和query_result，但思考过程已被存储2次
```

### 2. **重复发生的具体场景**

**场景：SQLPlanGenerator 生成包含 `/*FINAL_ANSWER*/` 标记的PLAN内容**

```
事件流程：
1. SQLPlanGenerator 流式生成：
   "/*PLANNING\n根据用户问题，我需要找出...\n/*FINAL_ANSWER*/..."

2. 第一次处理（第328-334行）：
   ✗ 注意：`/*PLANNING` 在内容开始，但被截断或包含其他内容
   
3. 第二次处理（第340-360行）：
   - author = 'SQLPlanGenerator'
   - 经过 _split_final_answer() 分割
   - 如果还有非标记前缀的内容，会再次发送
```

### 3. **前端接收与处理** （`Chat/index.tsx` 第158-168行）

```typescript
// 前端接收sql_plan和thinking都会追加
if (eventType === 'sql_plan') {
  appendToStreamMessage('sql_plan', chunk, mode);  // 追加方式
  return;
}

if (eventType === 'thinking') {
  appendToStreamMessage('thinking', chunk);  // 也是追加方式
  return;
}
```

**问题：** 如果后端发送了两次相同的内容（一次作为thinking，一次作为sql_plan），前端会分别追加到两个不同的消息对象中，或同一个消息中追加两次。

## 具体代码问题位置

### 文件：`my_agent/api/chat_routes.py`

#### 问题1：`_split_final_answer()` 函数逻辑不完整
- 位置：第164-180行
- 问题：标记检测可能不完全，导致部分内容未被正确过滤

#### 问题2：重复的 thinking_accumulated 赋值
- 位置：第328-334行 和 第355行
- 问题：SQLPlanGenerator的内容可能被添加两次
  ```python
  # 第一次
  thinking_accumulated += part.text  # 第331行
  
  # 第二次（如果没有正确continue）
  thinking_accumulated += chunk  # 第355行
  ```

#### 问题3：缺乏去重机制
- thinking_accumulated 在流式过程中累积，最后统一保存
- 但如果同一内容被多次处理，就会重复

## 修复方案

### 方案 1：改进 `_split_final_answer()` 函数（推荐）

**当前问题：** 标记检测不彻底

**修复思路：** 
```python
def _split_final_answer(author, text, buf, marker_seen):
    """更完善的标记检测"""
    if author != "SQLPlanGenerator":
        return text, False
    
    if marker_seen.get(author):
        return text, True
    
    pending = buf.get(author, "") + text
    idx = pending.find(PLAN_START_MARKER)
    
    if idx >= 0:
        buf[author] = ""
        marker_seen[author] = True
        # 只返回标记后的内容，防止重复
        after = pending[idx + len(PLAN_START_MARKER):]
        return after, True
    
    # 标记前的内容缓冲，不返回
    keep = len(PLAN_START_MARKER) - 1
    if len(pending) <= keep:
        buf[author] = pending
        return "", False
    buf[author] = pending[-keep:]
    return pending[:-keep], False
```

问题：这个函数已经正确实现，问题可能不在这里。

### 方案 2：在流式处理中添加去重检查（最直接）

**在 chat_routes.py 第323-345 行间添加去重逻辑：**

```python
# 跟踪已处理过的文本块
processed_chunks = {}

# 修改处理逻辑
current = visible_author_output.get(author, '')
# 防止重复的chunk
full_text = current + chunk
if author in processed_chunks and processed_chunks[author] == full_text:
    continue  # 跳过完全相同的重复内容

processed_chunks[author] = full_text
visible_author_output[author] = full_text
```

### 方案 3：改进前端展示（备选）

**在 Chat/index.tsx 中添加去重逻辑：**

```typescript
// 添加内容指纹检查
const contentFingerprints = new Set<string>();

const appendToStreamMessage = (
  type: NonNullable<ChatMessageType['type']>,
  chunk: string,
  mode: 'append' | 'replace' = 'append'
) => {
  // 生成内容指纹，防止完全相同的内容被追加两次
  const fingerprint = `${type}:${chunk.substring(0, 50)}`;
  if (contentFingerprints.has(fingerprint)) {
    return;  // 跳过重复内容
  }
  contentFingerprints.add(fingerprint);
  
  // 继续原有逻辑...
};
```

## 建议修复步骤

1. **优先级 - 高：** 在后端 `chat_routes.py` 的流式处理循环中添加去重检查
2. **优先级 - 中：** 审查 `_split_final_answer()` 函数是否完全过滤了所有标记
3. **优先级 - 低：** 在前端添加备用去重机制作为二级防护

## 测试验证

修复后验证步骤：
1. 提交包含"PLAN"的自然语言查询
2. 监控 SSE 事件流，检查是否有重复的 'thinking' 或 'sql_plan' 事件
3. 检查前端展示的卡片内容是否仍有重复
4. 查看浏览器开发者工具的 Network → EventSource 选项卡

