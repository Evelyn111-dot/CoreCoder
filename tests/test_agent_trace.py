
import time
import json
from types import SimpleNamespace
from unittest.mock import Mock

from corecoder.agent import Agent
from corecoder.runtime.trace import RuntimeTrace


def make_agent():
    """创建一个不依赖真实模型的 Agent"""
    agent = Agent.__new__(Agent)
    return agent


def test_single_tool_trace():
    agent = make_agent()
    trace = RuntimeTrace()

    # 模拟工具执行
    agent._exec_tool = Mock(return_value="file content")

    tc = SimpleNamespace(
        id="call_1",
        name="read_file",
        arguments={"path": "test.txt"},
    )

    result = agent._exec_tool_with_trace(
        tc,
        trace=trace,
        request_id="request_001",
    )

    assert result == "file content"
    assert len(trace.events) == 1

    event = trace.events[0]
    assert event["request_id"] == "request_001"
    assert event["event_type"] == "tool"
    assert event["name"] == "read_file"
    assert event["status"] == "success"
    assert event["duration_ms"] >= 0


def test_parallel_tool_trace():
    agent = make_agent()
    trace = RuntimeTrace()

    # 模拟 Hooks 和权限检查，避免测试依赖真实环境
    agent.hooks = None
    agent._pre_hooks = Mock(return_value=None)
    agent._permit = Mock(return_value=None)
    agent._post_hooks = Mock()

    def fake_exec(tc):
        time.sleep(0.05)
        return f"{tc.name} completed"

    agent._exec_tool = fake_exec

    tool_calls = [
        SimpleNamespace(
            id="call_1",
            name="read_file",
            arguments={},
        ),
        SimpleNamespace(
            id="call_2",
            name="search",
            arguments={},
        ),
    ]

    results = agent._exec_tools_parallel(
        tool_calls,
        trace=trace,
        request_id="request_002",
    )

    assert len(results) == 2
    assert len(trace.events) == 2

    names = {event["name"] for event in trace.events}
    assert names == {"read_file", "search"}

    for event in trace.events:
        assert event["event_type"] == "tool"
        assert event["status"] == "success"
        assert event["request_id"] == "request_002"
        assert event["duration_ms"] >= 40

def test_tool_failure_trace():
    agent = make_agent()
    trace = RuntimeTrace()

    # 模拟 _exec_tool 捕获异常后返回错误字符串
    agent._exec_tool = Mock(
        return_value="Error executing read_file: file not found"
    )

    tc = SimpleNamespace(
        id="call_3",
        name="read_file",
        arguments={"path": "missing.txt"},
    )

    result = agent._exec_tool_with_trace(
        tc,
        trace=trace,
        request_id="request_003",
    )

    assert result.startswith("Error executing")

    assert len(trace.events) == 1

    event = trace.events[0]

    assert event["status"] == "failed"
    assert event["event_type"] == "tool"
    assert event["name"] == "read_file"
    assert event["request_id"] == "request_003"
    assert "file not found" in event["error"]


def test_llm_duration_trace():
    agent = make_agent()
    trace = RuntimeTrace()

    # 初始化 Agent.chat() 需要的基本属性
    agent.messages = []
    agent.max_rounds = 3
    agent.context = SimpleNamespace(
        maybe_compress=Mock()
    )

    # 模拟一次耗时 200ms 的模型调用
    def fake_llm_chat(**kwargs):
        time.sleep(0.2)

        return SimpleNamespace(
            tool_calls=[],
            message={
                "role": "assistant",
                "content": "测试回答",
            },
            content="测试回答",
        )

    agent.llm = SimpleNamespace(
        chat=fake_llm_chat
    )

    agent._full_messages = Mock(return_value=[])
    agent._tool_schemas = Mock(return_value=[])

    result = agent.chat(
        "你好",
        trace=trace,
        request_id="request_llm_001",
    )

    # 检查回答
    assert result == "测试回答"

    # 检查 Trace
    assert len(trace.events) == 1

    event = trace.events[0]

    assert event["event_type"] == "llm"
    assert event["name"] == "chat"
    assert event["status"] == "success"
    assert event["request_id"] == "request_llm_001"

    # 模型模拟耗时 200ms，允许一定误差
    assert 180 <= event["duration_ms"] <= 300
def test_trace_json_export():

    trace = RuntimeTrace()

    trace.record_event(
        request_id="test-001",
        event_type="llm",
        name="chat",
        duration_ms=1000,
        status="success",
    )

    trace.record_event(
        request_id="test-001",
        event_type="tool",
        name="read_file",
        duration_ms=200,
        status="success",
    )

    trace.record_event(
        request_id="test-001",
        event_type="tool",
        name="grep",
        duration_ms=300,
        status="failed",
        error="File not found",
    )

    result = trace.export_json("test-001")

    data = json.loads(result)

    assert data["summary"]["total_events"] == 3
    assert data["summary"]["llm"]["count"] == 1
    assert data["summary"]["tool"]["count"] == 2
    assert data["summary"]["tool"]["failed_count"] == 1

    assert data["events"][0]["timestamp"] is not None