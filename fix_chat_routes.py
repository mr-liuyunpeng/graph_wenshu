import sys
path = r'my_agent\api\chat_routes.py'
with open(path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the line with "======= Agent 完成后"
start_idx = None
for i, l in enumerate(lines):
    if '======= Agent 完成后' in l:
        start_idx = i
        break

if start_idx is None:
    print('ERROR: marker not found')
    sys.exit(1)

# Find the last line before "@router.post("/feedback")"
end_idx = None
for i in range(start_idx, len(lines)):
    if 'router.post("/feedback")' in lines[i]:
        end_idx = i - 1
        break

if end_idx is None:
    print('ERROR: feedback not found')
    sys.exit(1)

print(f'Replacing lines {start_idx+1} to {end_idx+1}')

replacement = '''            # ======== Agent 完成 → 最终卡片 ========
            final_session = await session_service.get_session(
                app_name="sql_query", user_id="user", session_id=session.id,
            )
            final_state = final_session.state if final_session else {}

            sql = final_state.get("sql", "")
            query_result = final_state.get("query_result", "")
            database_data = final_state.get("database_data", "")
            plot_metadata = final_state.get("plot_metadata", "")
            plot_data = final_state.get("plot_data", "")

            # 卡片1: SQL 语句
            if sql:
                yield _sse({'type': 'sql', 'content': sql})

            # 卡片2: 查询数据
            clean_result = _clean_process_tags(query_result)
            if clean_result:
                yield _sse({'type': 'query_result', 'content': clean_result})
            elif database_data:
                normalized = _normalize_query_result(database_data)
                if normalized:
                    yield _sse({'type': 'query_data', 'content': '', 'queryResult': normalized})

            # 卡片3: 图表
            plot_payload = {}
            if plot_metadata:
                pm = _parse_json_like(plot_metadata)
                if pm: plot_payload["metadata"] = pm
                else: plot_payload["metadataRaw"] = str(plot_metadata)
            if database_data:
                dd = _parse_json_like(database_data)
                if dd is not None: plot_payload["data"] = dd
                else: plot_payload["rawData"] = str(database_data)[:2000]
            if plot_data:
                pd = _parse_json_like(plot_data)
                if pd: plot_payload["plotData"] = pd
            if plot_payload:
                yield _sse({'type': 'plot', 'content': '', **plot_payload})

            # 保存
            if thinking_accumulated.strip():
                thinking_msg_id = save_message(
                    payload.session_id, "assistant",
                    thinking_accumulated.strip(), "thinking"
                )
            accumulated = "\\n".join(filter(None, [clean_result or "", sql]))
            assistant_msg_id = save_message(
                payload.session_id, "assistant",
                accumulated or "查询完成", "text"
            )

        except Exception as e:
            yield _sse({'type': 'error', 'content': f'运行错误: {str(e)}'})
            if not assistant_msg_id:
                save_message(payload.session_id, "assistant", f"错误: {e}", "text")

        yield _sse({'type': 'done', 'content': '', 'messageId': assistant_msg_id, 'thinkingMessageId': thinking_msg_id})
'''

new_lines = lines[:start_idx] + replacement.splitlines(keepends=True) + ['\n'] + lines[end_idx+1:]

with open(path, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print('Done')
