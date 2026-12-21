"""通知按错误语义归类，但不改写执行结果、历史或重试依据。"""

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.notification import build_notification_content
from app.plugins.autosignin.result import SiteResult, solve_failure_is_transient


def _run_signin(plugin, monkeypatch, results, retry_keyword="错误|失败", auto_cf=0, rich=False):
    """用替身站点驱动真实任务入口，返回保存的签到历史，供重试与优选断言。"""
    plugin._notify = True
    plugin._rich_notify = rich
    plugin._clean = False
    plugin._auto_cf = auto_cf
    plugin._queue_cnt = 1
    plugin._retry_keyword = retry_keyword
    for method in ("post_message", "save_data", "update_config", "_clean_history"):
        monkeypatch.setattr(plugin, method, Mock())
    monkeypatch.setattr(plugin, "get_data", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_AutoSignIn__custom_sites", Mock(return_value=[]))
    plugin.eventmanager = SimpleNamespace(send_event=Mock())
    monkeypatch.setattr("app.plugins.autosignin.SitesHelper", lambda: SimpleNamespace(
        get_indexers=lambda: [{"id": index, "name": result.site_name} for index, result in enumerate(results, 1)]))
    monkeypatch.setattr(plugin, "signin_site", Mock(side_effect=lambda site: results[site["id"] - 1]))

    history = plugin._AutoSignIn__do(datetime(2026, 12, 1), "签到", list(range(1, len(results) + 1)))

    saved = next(call.kwargs["value"] for call in plugin.save_data.call_args_list
                 if call.kwargs.get("key") == "签到-2026-12-01")
    return history, saved


def _sent_actions(plugin, action):
    """提取插件发出的指定动作事件数量。"""
    return sum(1 for call in plugin.eventmanager.send_event.call_args_list
               if call.args[1].get("action") == action)


def test_history_results_keep_turnstile_code_for_later_runs(monkeypatch):
    """历史结果一并保留解盾错误码，后续轮次才能区分上次失败的类别；普通结果记为空串。"""
    plugin = object.__new__(AutoSignIn)
    results = [SiteResult("成功站", "签到成功", True, True),
               SiteResult("失败站", "签到失败，状态码：503！", False),
               SiteResult("解盾站", "签到失败，解盾服务配置错误，请检查设置", False, code="unauthorized")]
    _, saved = _run_signin(plugin, monkeypatch, results)
    assert [saved["results"][key] for key in ("1", "2", "3")] == [
        {"success": True, "message": "签到成功", "logged_in": True, "code": ""},
        {"success": False, "message": "签到失败，状态码：503！", "logged_in": False, "code": ""},
        {"success": False, "message": "签到失败，解盾服务配置错误，请检查设置", "logged_in": False, "code": "unauthorized"},
    ]


@pytest.mark.parametrize("code,expected", [("unauthorized", []), ("queue_full", [1]), ("", [1])])
def test_login_task_reuses_turnstile_code_from_signin_history(monkeypatch, code, expected):
    """登录任务复用本轮签到结果时带上解盾错误码，重试分类与签到轮次一致，不重复访问站点。"""
    plugin = object.__new__(AutoSignIn)
    plugin._sign_sites = [1]
    plugin._login_sites = [1]
    data = {}
    plugin._notify = True
    plugin._rich_notify = False
    plugin._clean = False
    plugin._auto_cf = 0
    plugin._queue_cnt = 1
    plugin._retry_keyword = "错误|失败"
    plugin._start_time = None
    plugin._end_time = None
    plugin.update_config = Mock()
    plugin.post_message = Mock()
    plugin.get_data = Mock(side_effect=lambda key=None: data.get(key) if key else [])
    plugin.save_data = Mock(side_effect=lambda key, value: data.update({key: value}))
    monkeypatch.setattr(plugin, "_AutoSignIn__custom_sites", Mock(return_value=[]))
    failure = SiteResult("解盾站", "签到失败，解盾服务繁忙" if code else "签到失败，状态码：503！", False, code=code)
    monkeypatch.setattr("app.plugins.autosignin.SitesHelper", lambda: SimpleNamespace(
        get_indexers=lambda: [{"id": 1, "name": "解盾站"}]))
    signin = Mock(return_value=failure)
    login = Mock(return_value=SiteResult("解盾站", "模拟登录失败", False))
    monkeypatch.setattr(plugin, "signin_site", signin)
    monkeypatch.setattr(plugin, "login_site", login)

    plugin.sign_in()

    today = datetime.now().strftime("%Y-%m-%d")
    signin.assert_called_once()
    login.assert_not_called()
    assert data[f"签到-{today}"]["retry"] == ([] if code == "unauthorized" else [1])
    assert data[f"登录-{today}"]["retry"] == expected
    assert data[f"登录-{today}"]["results"]["1"]["code"] == code


@pytest.mark.parametrize("code", ["queue_full", "queue_timeout", "internal_error", "upstream_unreachable",
                                 "cloudflare_rejected", "shutting_down", "solve_timeout", "service_unreachable",
                                 "invalid_response"])
def test_transient_turnstile_failures_enter_retry_list(monkeypatch, code):
    """临时故障下一轮 cron 自动重试该站点。"""
    plugin = object.__new__(AutoSignIn)
    failure = SiteResult("解盾站", "签到失败，解盾服务繁忙", False, code=code)
    _, saved = _run_signin(plugin, monkeypatch, [SiteResult("成功站", "签到成功", True, True), failure])
    assert saved["retry"] == [2]
    assert saved["results"]["2"] == {"success": False, "message": failure.message, "logged_in": False, "code": code}


@pytest.mark.parametrize("code", ["unauthorized", "unknown_profile", "proxy_required", "invalid_proxy",
                                 "invalid_request", "payload_too_large", "not_found", "method_not_allowed",
                                 "unsupported_challenge", "challenge_page_not_cleared", "not_configured",
                                 "identity_unavailable", "proxy_mismatch", "identity_mismatch"])
def test_persistent_turnstile_failures_stay_out_of_retry_list(monkeypatch, code):
    """配置错误、身份 / 出口核对不过与能力不支持每轮重试只会白占线程，不进重试；真实原因仍保留在历史与通知。"""
    plugin = object.__new__(AutoSignIn)
    failure = SiteResult("解盾站", "签到失败，解盾服务配置错误，请检查设置", False, code=code)
    _, saved = _run_signin(plugin, monkeypatch, [SiteResult("成功站", "签到成功", True, True), failure])
    assert saved["retry"] == []
    assert saved["results"]["2"]["message"] == failure.message
    plugin.post_message.assert_called_once()
    assert failure.message in plugin.post_message.call_args.kwargs["text"]


@pytest.mark.parametrize("code,expected", [("queue_full", [1]), ("unauthorized", []), ("", [1])])
def test_persistent_turnstile_failures_are_not_selected_by_retry_keyword(monkeypatch, code, expected):
    """重试关键词命中默认的「失败」字样；持久类即使命中关键词也不进重试，普通失败不受影响。"""
    plugin = object.__new__(AutoSignIn)
    failure = SiteResult("解盾站", "签到失败，解盾服务繁忙" if code else "签到失败，状态码：503！", False, code=code)
    _, saved = _run_signin(plugin, monkeypatch, [failure])
    assert saved["retry"] == expected


@pytest.mark.parametrize("code,expected_speedtests", [("queue_full", 0), ("unauthorized", 0), ("", 1)])
def test_auto_cf_speedtest_excludes_turnstile_failures(monkeypatch, code, expected_speedtests):
    """IP 优选换的是站点解析，与解盾服务故障无关；带错误码的失败不计入优选触发数量。"""
    plugin = object.__new__(AutoSignIn)
    failure = SiteResult("解盾站", "签到失败，解盾服务繁忙" if code else "签到失败，状态码：503！", False, code=code)
    _, saved = _run_signin(plugin, monkeypatch, [failure], auto_cf=1)
    assert _sent_actions(plugin, "cloudflare_speedtest") == expected_speedtests
    assert saved["retry"] == ([] if code == "unauthorized" else [1])
    assert all(call.args[1].get("action") != "site_refresh" for call in plugin.eventmanager.send_event.call_args_list)


_FORBIDDEN_IN_SOLVE_NOTICE = ("unauthorized", "token", "429")


@pytest.mark.parametrize("code", ["unauthorized", "unknown_profile", "queue_full", "unsupported_challenge"])
def test_solve_service_notification_hides_code_and_only_logs_it(monkeypatch, code):
    """通知只写「解盾服务异常」与文案，不含账号、令牌与状态码字样；错误码只进日志。"""
    plugin = object.__new__(AutoSignIn)
    logged = Mock()
    # 宿主日志器不向根传播，直接在插件使用的日志入口上观察。
    monkeypatch.setattr("app.plugins.autosignin.logger", SimpleNamespace(warning=logged, debug=Mock(), info=Mock()))
    failure = SiteResult("解盾站", "签到失败，解盾服务繁忙" if code == "queue_full" else "签到失败，解盾服务配置错误，请检查设置",
                         False, code=code)
    _, _saved = _run_signin(plugin, monkeypatch, [failure], rich=True)

    kwargs = plugin.post_message.call_args.kwargs
    rich = kwargs["rich_content"]
    rendered = "\n".join(f"{block.title or ''}\n{block.text or ''}" for block in rich.blocks)
    # 纯文本保留原文且不含禁用字样；类别标题只出现在优化通知摘要里。
    assert "【解盾站】" + failure.message in kwargs["text"]
    assert code not in kwargs["text"] and code not in rendered
    for text in (kwargs["text"], rendered):
        assert all(word not in text.lower() for word in _FORBIDDEN_IN_SOLVE_NOTICE)
    # 新版结构：失败分组是首个块，原因与站点列表以「原因：站点」呈现，统计移入 fields。
    assert [(block.title, block.collapsed) for block in rich.blocks] == [("登录或访问失败 · 1", False)]
    assert _parse_group_lines(rich.blocks[0].text) == [
        ("解盾服务异常", "解盾站 ↻" if code == "queue_full" else "解盾站")]
    # 原始结果不改写，错误码进日志供与服务端日志对齐。
    assert failure.code == code
    assert any(f"code={code}" in str(call.args[0]) for call in logged.call_args_list)



# 契约 §10 的错误码表：retryable=true 的码与服务端可重试语义一致，其余为配置或能力边界类。
@pytest.mark.parametrize("code,expected", [
    ("queue_full", True), ("queue_timeout", True), ("internal_error", True),
    ("upstream_unreachable", True), ("cloudflare_rejected", True), ("shutting_down", True),
    ("solve_timeout", True),
    # 宿主门面在服务不可达 / 非 JSON 时本地生成的可重试码；未配置属于要改配置，不入重试。
    ("service_unreachable", True), ("invalid_response", True),
    ("unauthorized", False), ("unknown_profile", False), ("proxy_required", False),
    ("invalid_proxy", False), ("invalid_request", False), ("payload_too_large", False),
    ("not_found", False), ("method_not_allowed", False), ("unsupported_challenge", False),
    ("challenge_page_not_cleared", False), ("not_a_challenge_page", False),
    ("clearance_submit_unknown", False), ("internal_storage_error", False), ("missing_set_cookies", False),
    # 插件本地核对失败与老宿主门面的身份不可用：持久类。
    ("not_configured", False), ("identity_unavailable", False), ("proxy_mismatch", False), ("identity_mismatch", False),
    ("", False), (None, False),
])
def test_turnstile_failure_codes_split_into_transient_and_persistent(code, expected):
    """瞬时类只认解盾服务码（契约 retryable 与宿主本地可重试码）；配置、能力边界、本地核对与未知码均为持久类。"""
    assert solve_failure_is_transient(code) is expected


def test_solve_failure_transient_only_accepts_string_codes():
    """入参做 strip，非字符串按空码处理为持久类，不会因异常类型炸掉重试分流。"""
    assert solve_failure_is_transient("  queue_full  ") is True
    assert solve_failure_is_transient(0) is False and solve_failure_is_transient(None) is False


# 解盾失败的真实文案由 08 票定义；这里故意用最坏文案验证优先级：登录失效规则会抢先匹配
# unauthorized / token 字样，防护规则会抢先匹配 Cloudflare 字样，带 code 的结果必须先归新类别。
@pytest.mark.parametrize("message", [
    "签到失败，解盾服务配置错误，请检查设置",
    "签到失败，cfsolve 配置错误（unauthorized）",
    "签到失败，turnstile token 校验失败",
    "签到失败，签到页被 Cloudflare 挑战，请打开站点浏览器仿真",
    "签到失败，解盾服务繁忙（queue_full，HTTP 429）",
])
@pytest.mark.parametrize("code", ["unauthorized", "unknown_profile", "queue_full", "unsupported_challenge"])
def test_turnstile_failure_goes_to_solve_service_category_before_other_rules(message, code):
    """带错误码的失败先归「解盾服务异常」，不被登录失效、凭据或 Cloudflare 防护类抢走。"""
    result = SiteResult("测试站", message, False, code=code)
    content = build_notification_content("2026-12-01", "签到", [result], 1, [1], [1])
    assert [(block.title, block.collapsed) for block in content.blocks] == [("登录或访问失败 · 1", False)]
    assert _parse_group_lines(content.blocks[0].text) == [("解盾服务异常", "测试站 ↻")]
    assert result.message == message and not result.completed


def test_same_messages_without_code_keep_their_original_categories():
    """普通失败仍按原文案分类；只有文案本身写明解盾服务的才按文案归入新类别。"""
    results = [SiteResult("凭据站", "签到失败，cfsolve 配置错误（unauthorized）", False),
               SiteResult("防护站", "签到失败，签到页被 Cloudflare 挑战，请打开站点浏览器仿真", False),
               SiteResult("限流站", "签到失败，状态码：429！", False)]
    content = build_notification_content("2026-12-01", "签到", results, 3, [], [1, 2, 3])
    assert [(block.title, block.collapsed) for block in content.blocks] == [("登录或访问失败 · 3", False)]
    assert _parse_group_lines(content.blocks[0].text) == [
        ("Cookie / Token / 登录状态异常", "凭据站"),
        ("Cloudflare 防护验证失败", "防护站"),
        ("站点访问频率受限（HTTP 429）", "限流站"),
    ]


def test_turnstile_failures_with_different_codes_share_one_group_but_keep_distinct_messages():
    """不同错误码的解盾失败归入同一类别，全部站点保留，重试标记按重试列表。"""
    results = [SiteResult("瞬时站", "签到失败，解盾服务繁忙", False, code="queue_full"),
               SiteResult("配置站", "签到失败，解盾服务配置错误，请检查设置", False, code="unauthorized"),
               SiteResult("成功站", "签到成功", True, True)]
    content = build_notification_content("2026-12-01", "签到", results, 3, [1], [1, 2, 3])
    assert [(block.title, block.collapsed) for block in content.blocks] == [
        ("登录或访问失败 · 2", False),
        ("确认签到成功 · 1", True),
    ]
    assert _parse_group_lines(content.blocks[0].text) == [("解盾服务异常", "瞬时站 ↻、配置站")]
    assert _parse_group_lines(content.blocks[1].text) == [("签到成功", "成功站")]
    counts = {field.label: field.value for field in content.fields}
    assert (counts["确认签到"], counts["仅登录"], counts["失败"]) == ("1 个", "0 个", "2 个")


def _parse_group_lines(text: str) -> list[tuple[str, str]]:
    """按行解析分组段落中的“原因：站点列表”条目。"""
    return [tuple(line.split("：", 1)) for line in text.splitlines()]


@pytest.mark.parametrize("message", [
    "Cookie已失效",
    "签到失败，Cookie失效",
    "模拟登录失败： cookie 已失效！",
    "COOKIE 过期",
    "Cookie不正确",
    "Cookie不对",
    "未识别到登录状态",
    "未识别到登录状态；Cookie已失效",
    "Cookie已失效；未识别到登录状态",
    "状态码：404！；未识别到登录状态",
    "未识别到登录状态；状态码：404！",
    "状态码：404！；Cookie已失效",
    "签到失败，Cookie已失效；模拟登录失败，Cookie已失效",
    "Token登录态已失效，请重新登录站点后更新Token",
    "个人 API Key 已失效或权限不足",
    "Authorization 已失效或权限不足",
    "请先登录",
    "需要重新登录",
    "Invalid token",
    "Cookie expired",
    "Token invalid",
    "HTTP 401",
    "状态码：401！",
    "接口信息" * 100 + "；Cookie已失效",
])
def test_login_failures_share_one_semantic_group(message):
    """登录证据缺失与凭据失效共用中性分类，不受附带 404、前缀、大小写和顺序影响。"""
    result = SiteResult("测试站", message, False)
    content = build_notification_content("2026-11-11", "签到", [result], 1, [1], [1])
    assert _parse_group_lines(content.blocks[0].text) == [
        ("Cookie / Token / 登录状态异常", "测试站 ↻"),
    ]
    assert result.message == message
    assert not result.completed


@pytest.mark.parametrize("messages,expected", [
    (["未配置站点地址或Cookie", "未配置站点Token（需填写浏览器登录态Authorization）",
      "缺少个人 API Key 或兼容 Authorization 信息", "缺少站点信息", "Cookie为空"], "站点配置缺失"),
    (["站点被Cloudflare防护，请打开站点浏览器仿真", "无法通过Cloudflare！"], "Cloudflare 防护验证失败"),
    (["验证码错误", "未获取到验证码", "invalid_imagehash"], "验证码获取或校验失败"),
    (["HTTPSConnectionPool: Read timed out. (read timeout=60)", "连接超时", "HTTP 408"], "网络请求超时"),
    (["无法打开网站！", "无法访问网站", "请检查站点连通性", "无法打开签到页",
      "提交签到请求无响应", "ConnectionError: Connection refused", "NameResolutionError: failed to resolve"],
     "网络连接失败"),
    (["状态码：403！", "HTTP 403"], "站点访问被拒绝（HTTP 403）"),
    (["状态码：429！", "HTTP 429"], "站点访问频率受限（HTTP 429）"),
    (["状态码：500！", "HTTP 502", "HTTP 503"], "站点服务异常（HTTP 5xx）"),
    (["状态码：404！", "HTTP 404"], "HTTP 状态异常（404）"),
    (["状态码：466！", "模拟登录失败，状态码：466"], "HTTP 状态异常（466）"),
    (["状态码：404！；状态码：466！", "HTTP 466；HTTP 404"], "HTTP 状态异常（404 / 466）"),
    (["站点返回空页面", "签到接口返回数据异常", "Incorrect CSRF token",
      "未获取到相关签到参数"], "站点页面或接口解析异常"),
    (["未确认签到结果", "接口未确认访问时间更新", "签到页状态未知",
      "提交后未确认到签到成功状态", "未返回可确认的结果"], "站点返回结果未确认"),
    (["", "签到失败", "模拟登录失败"], "未返回具体失败原因"),
])
def test_other_known_failures_keep_separate_categories(messages, expected):
    """配置、防护、验证码、网络、HTTP 与页面问题独立归类，已知同义文案只出现一组。"""
    results = [SiteResult(f"站点{index}", message, False) for index, message in enumerate(messages)]
    ids = list(range(len(results)))
    content = build_notification_content("2026-11-11", "签到", results, len(results), [], ids)
    assert _parse_group_lines(content.blocks[0].text) == [
        (expected, "、".join(result.site_name for result in results)),
    ]


@pytest.mark.parametrize("message,expected", [
    ("未配置站点地址或Cookie；Cookie已失效", "站点配置缺失"),
    ("状态码：503！；Cookie已失效", "Cookie / Token / 登录状态异常"),
    ("站点被Cloudflare防护；未识别到登录状态", "Cloudflare 防护验证失败"),
    ("验证码错误；未识别到登录状态", "验证码获取或校验失败"),
    ("Read timed out；未识别到登录状态", "网络请求超时"),
    ("无法打开网站！；未识别到登录状态", "网络连接失败"),
    ("状态码：403！；未识别到登录状态", "站点访问被拒绝（HTTP 403）"),
    ("状态码：429！；未识别到登录状态", "站点访问频率受限（HTTP 429）"),
    ("状态码：503！；未识别到登录状态", "站点服务异常（HTTP 5xx）"),
    ("Incorrect CSRF token；未识别到登录状态", "站点页面或接口解析异常"),
    ("CSRF Token已失效；未识别到登录状态", "站点页面或接口解析异常"),
    ("CSRF_token已失效；未识别到登录状态", "站点页面或接口解析异常"),
    ("CSRF-token已失效；未识别到登录状态", "站点页面或接口解析异常"),
    ("未确认签到结果；状态码：466！", "HTTP 状态异常（466）"),
    ("状态码：466！；未识别到登录状态", "HTTP 状态异常（466）"),
    ("状态码：404！；状态码：466！；未识别到登录状态", "HTTP 状态异常（404 / 466）"),
])
def test_specific_causes_take_priority_over_missing_login_evidence(message, expected):
    """未识别登录只是证据不足，不能覆盖明确的配置、防护、网络或站点错误。"""
    content = build_notification_content("2026-11-11", "签到", [SiteResult("测试站", message, False)], 1, [], [1])
    assert _parse_group_lines(content.blocks[0].text) == [(expected, "测试站")]


def test_unknown_errors_and_completed_results_are_not_reclassified():
    """无法识别的业务原因保留原文，完成状态仍只由结构化结果决定。"""
    messages = ["账号已被封禁", "Cookie有效，站点业务错误", "Cookie未失效，9点前不签到", "相同前缀" * 80 + "原因一",
                "相同前缀" * 80 + "原因二"]
    failed = [SiteResult(f"失败站{index}", message, False) for index, message in enumerate(messages)]
    results = failed + [SiteResult("成功站", "Cookie更新后签到成功", True, True),
                        SiteResult("保号站", "登录成功，签到未确认", False, True)]
    content = build_notification_content("2026-11-11", "签到", results, len(results), [], list(range(len(results))))
    failed_lines = _parse_group_lines(content.blocks[0].text)
    assert [reason for reason, _ in failed_lines[:3]] == messages[:3]
    assert [names for _, names in failed_lines] == [result.site_name for result in failed]
    assert _parse_group_lines(content.blocks[1].text) == [("登录成功，签到未确认", "保号站")]
    assert _parse_group_lines(content.blocks[2].text) == [("Cookie更新后签到成功", "成功站")]
    field_map = {field.label: field.value for field in content.fields}
    assert (field_map["确认签到"], field_map["仅登录"], field_map["失败"]) == ("1 个", "1 个", "5 个")


def test_reported_48_sites_have_three_failure_categories_and_keep_all_names():
    """回放 11 月 11 日的 48 站报告，失败从七组归为三组，全部站点及重试标记保留。"""
    from app.adapters.external.telegram import telegram_notification_rich_source
    from app.modules.telegram.telegram import Telegram
    from app.schemas.message import Message

    rows = json.loads((Path(__file__).parent / "fixtures/notification_48.json").read_text())
    results = [SiteResult(row["name"], row["message"], row["success"], row["logged_in"]) for row in rows]
    content = build_notification_content("2026-11-11", "签到", results, 48, list(range(11)), list(range(48)))
    assert [(field.label, field.value) for field in content.fields] == [
        ("日期", "2026-11-11"),
        ("方式", "自动签到"),
        ("已选", "48 个"),
        ("本次", "48 个"),
        ("确认签到", "30 个"),
        ("仅登录", "7 个"),
        ("失败", "11 个"),
        ("下次执行", "11 个"),
    ]
    assert [(block.title, block.collapsed) for block in content.blocks] == [
        ("登录或访问失败 · 11", False),
        ("仅确认登录 · 签到未确认 · 7", True),
        ("确认签到成功 · 30", True),
    ]
    assert _parse_group_lines(content.blocks[0].text) == [
        ("Cookie / Token / 登录状态异常", "我堡 ↻、藏宝阁 ↻、冬樱 ↻、1PTBA ↻、天雪 ↻、铂金学院 ↻、烧包乐园 ↻、AGSVPT ↻、星空 ↻"),
        ("站点配置缺失", "高清杜比 ↻"),
        ("网络连接失败", "雨 ↻"),
    ]
    names = [
        name.removesuffix(" ↻")
        for block in content.blocks
        for _, group_names in _parse_group_lines(block.text)
        for name in group_names.split("、")
    ]
    assert sorted(names) == sorted(row["name"] for row in rows)
    assert sum((block.text or "").count("↻") for block in content.blocks) == 11
    assert [result.message for result in results] == [row["message"] for row in rows]

    message = Message(title="【站点自动签到】", text="完整原始结果", rich_content=content,
                      link="https://example.com/#/plugins?tab=installed&id=AutoSignIn")
    chunks = Telegram._build_rich_message_chunks(*telegram_notification_rich_source(message))
    body = "".join(chunk["html"] for chunk in chunks)
    assert "<h3>站点自动签到</h3>" in body
    assert "<table bordered striped compact>" in body
    assert body.count("<blockquote expandable>") == 2
    assert "<footer>仅登录不计入签到成功。↻ 表示下次执行。</footer>" in body
    assert all(row["name"] in body for row in rows)
    assert '<a href="https://example.com/#/plugins?tab=installed&amp;id=AutoSignIn">查看详情</a>' in body


@pytest.mark.parametrize("rich_enabled", [True, False])
def test_notification_classification_preserves_history_retry_and_plain_text(monkeypatch, rich_enabled):
    """语义分组只影响富文本摘要，历史、自动更新 Cookie、重试与纯文本保留真实原文。"""
    results = [SiteResult("失效站", "签到失败，未识别到登录状态；Cookie已失效", False),
               SiteResult("未确认站", "签到失败，状态码：404！；未识别到登录状态", False)]
    plugin = object.__new__(AutoSignIn)
    plugin._notify = True
    plugin._rich_notify = rich_enabled
    plugin._clean = False
    plugin._auto_cf = 0
    plugin._retry_keyword = "Cookie已失效"
    for method in ("post_message", "save_data", "update_config", "_clean_history"):
        monkeypatch.setattr(plugin, method, Mock())
    monkeypatch.setattr(plugin, "get_data", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_AutoSignIn__custom_sites", Mock(return_value=[]))
    monkeypatch.setattr(plugin, "eventmanager", SimpleNamespace(send_event=Mock()), raising=False)
    monkeypatch.setattr("app.plugins.autosignin.SitesHelper", lambda: SimpleNamespace(
        get_indexers=lambda: [{"id": index, "name": result.site_name} for index, result in enumerate(results, 1)]))
    monkeypatch.setattr(plugin, "signin_site", Mock(side_effect=lambda site: results[site["id"] - 1]))

    history = plugin._AutoSignIn__do(datetime(2026, 11, 11), "签到", [1, 2])

    assert [history[str(index)]["message"] for index in (1, 2)] == [result.message for result in results]
    saved_history = next(call.kwargs["value"] for call in plugin.save_data.call_args_list
                         if call.kwargs.get("key") == "签到-2026-11-11")
    assert saved_history["retry"] == [1, 2]
    assert saved_history["results"] == history
    plugin.eventmanager.send_event.assert_called_once()
    assert plugin.eventmanager.send_event.call_args.args[1] == {"site_id": 1, "action": "site_refresh"}
    plugin.post_message.assert_called_once()
    notification = plugin.post_message.call_args.kwargs
    assert all(result.message in notification["text"] for result in results)
    assert ("rich_content" in notification) is rich_enabled
    assert notification["notice_type"] == "signin"
    assert notification["template_vars"] == {
        "day": "2026-11-11",
        "action": "签到",
        "total": 2,
        "executed": 2,
        "succeeded": 0,
        "login_only": 0,
        "failed": 2,
        "retry_count": 2,
    }
    if rich_enabled:
        assert _parse_group_lines(notification["rich_content"].blocks[0].text) == [
            ("Cookie / Token / 登录状态异常", "失效站 ↻、未确认站 ↻"),
        ]
