"""通用签到路径的 Turnstile 分支：解盾身份贯穿探测、解盾、提交与回读。"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.result import SiteResult

_LOGIN = '<a href="logout.php">退出</a>'
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/158.0.0.0 Safari/537.36"
_SITEKEY = "0x4AAAAAAA_signin_sitekey"
_PROXY = "http://user:p%40ss@proxy.example:8080"
_FORM = ('<form id="frmSignin" action="attendance.php" method="post">'
         '<input type="hidden" name="csrf_token" value="abc">'
         f'<div class="cf-turnstile" data-sitekey="{_SITEKEY}" data-action="signin" data-cdata="user-42"'
         ' data-response-field-name="cf_token"></div>'
         '<input type="submit" value="签到"></form>')
_SIGNED = _LOGIN + "<span>今日已签到</span>"


def _response(text="", status=200, url=None):
    """构造带最终地址与 Cookie 接口的站点响应，模拟重定向后的 res.url。"""
    return SimpleNamespace(status_code=status, text=text, content=text.encode(),
                           url=url or "https://pt.example/attendance.php",
                           cookies=SimpleNamespace(get_dict=lambda: {"c_lang": "en"}))


# 服务回显的脱敏出口：与 _PROXY 去掉凭据后的 host:port 一致。
_PROXY_HOST = "http://proxy.example:8080"


def _solved(token="tok-1", ok=True, code="", retryable=False, retry_with="none", user_agent=_UA,
            proxy_host=_PROXY_HOST):
    """按宿主门面的 CfSolveResult 形状构造解盾结果。"""
    return SimpleNamespace(ok=ok, code=code, retryable=retryable, retry_with=retry_with,
                           request_id="req-1", proxy_host=proxy_host, user_agent=user_agent,
                           turnstile=SimpleNamespace(token=token, response_field_name="cf-turnstile-response"))


def _identity_result(ok=True, code="", retryable=False, user_agent=_UA):
    """按宿主门面 query_identity() 的 CfSolveResult 形状构造身份查询结果。"""
    return SimpleNamespace(ok=ok, code=code, retryable=retryable, user_agent=user_agent if ok else "")


@pytest.fixture
def cloudflare(monkeypatch):
    """注入最小 app.sdk.cloudflare 假门面，五个函数均为 Mock，由用例决定返回形状。

    默认让 identity() 与 query_identity() 对同一份身份结果达成一致，用例按需只改 query_identity。
    """
    facade = ModuleType("app.sdk.cloudflare")
    identity = SimpleNamespace(profile="chrome-158-windows", user_agent=_UA)
    facade.identity = Mock(return_value=identity)
    facade.query_identity = Mock(return_value=_identity_result())
    facade.proxy_url = Mock(return_value=_PROXY)
    facade.solve_turnstile = Mock(return_value=_solved())
    facade.solve_clearance = Mock()
    monkeypatch.setitem(sys.modules, "app.sdk.cloudflare", facade)
    return facade


def _unavailable_identity(cloudflare, code, retryable):
    """宿主未配置或不可达：identity() 折叠成 None，带码入口给出具体原因。"""
    cloudflare.identity = Mock(return_value=None)
    cloudflare.query_identity = Mock(return_value=_identity_result(ok=False, code=code, retryable=retryable))


def _requests(monkeypatch, pages, posts=None):
    """用同一实例回放 GET 序列并记录 POST，模拟 RequestUtils 的 session 模式。"""
    instance = SimpleNamespace(
        get_res=Mock(side_effect=pages),
        post_res=Mock(side_effect=posts) if posts else Mock(return_value=_response("<html>ok</html>")),
        update_cookies=Mock(),
        close=Mock(),
    )
    factory = Mock(return_value=instance)
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", factory)
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(
        PROXY={"https": "http://proxy.example"}, PROXY_SERVER={"server": "http://proxy.example"}))
    return factory


def test_container_site_signs_in_with_one_identity_and_session(monkeypatch, cloudflare):
    """容器型端到端：探测、提交、回读走同一 session、同一解盾身份、同一代理，字段名按容器声明。"""
    # 首次 GET 用站点 UA 读到容器页；探测 GET 用解盾身份重读同一页；回读 GET 确认已签到。
    get_res = Mock(side_effect=[_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])
    post_res = Mock(return_value=_response(_LOGIN + "<p>签到成功</p>"))
    factory = Mock(return_value=SimpleNamespace(get_res=get_res, post_res=post_res, update_cookies=Mock(), close=Mock()))
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", factory)
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(
        PROXY={"https": "http://proxy.example"}, PROXY_SERVER={"server": "http://proxy.example"}))

    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": True})

    assert result == SiteResult("测试站", "签到成功", True, True)
    # 门面：按站点代理开关三态传入，解盾显式带 sitekey/action/cdata 与探测最终地址。
    cloudflare.proxy_url.assert_called_once_with(use_proxy=True, proxies={"https": "http://proxy.example"})
    cloudflare.solve_turnstile.assert_called_once()
    kwargs = cloudflare.solve_turnstile.call_args.kwargs
    assert kwargs["sitekey"] == _SITEKEY and kwargs["action"] == "signin" and kwargs["cdata"] == "user-42"
    assert kwargs["response_field_name"] == "cf_token" and kwargs["proxy"] == _PROXY
    assert cloudflare.solve_turnstile.call_args.args == ("https://pt.example/attendance.php",)
    # 请求：首次 GET 用站点 UA 与站点代理；探测、提交与回读共用同一 session 实例，UA 是解盾身份，代理是解析出的出口。
    assert factory.call_count == 2
    first, probe = [call.kwargs for call in factory.call_args_list]
    assert first["ua"] == "site-ua" and "use_session" not in first
    assert probe["ua"] == _UA and probe["use_session"] is True
    assert probe["proxies"] == {"http": _PROXY, "https": _PROXY} and probe["cookies"] == "uid=1"
    assert [call.kwargs["url"] for call in get_res.call_args_list] == ["https://pt.example/attendance.php"] * 3
    data = post_res.call_args.kwargs["data"]
    assert data == {"csrf_token": "abc", "cf_token": "tok-1"}


def test_already_signed_site_does_not_solve_or_submit(monkeypatch, cloudflare):
    """今天已签到的站点直接成功，不解盾、不提交。"""
    factory = _requests(monkeypatch, [_response(_SIGNED)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result == SiteResult("测试站", "签到成功", True, True)
    # 首次 GET 已确认签到，不进入 Turnstile 分支：不查身份、不解盾、不提交。
    cloudflare.identity.assert_not_called()
    cloudflare.solve_turnstile.assert_not_called()
    factory.return_value.post_res.assert_not_called()
    assert factory.return_value.get_res.call_count == 1


def test_unconfirmed_readback_is_not_success(monkeypatch, cloudflare):
    """提交后回读确认不成立时不判成功，失败带 code 可见且不伪装。"""
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_LOGIN + "<p>请完成验证</p>")])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result.success is False and result.logged_in is False and not result.completed
    assert "失败" in result.message and result.code
    factory.return_value.post_res.assert_called_once()
    # 探测与回读各一次，在同一 session 实例上且会话随后关闭。
    assert factory.return_value.get_res.call_count == 3
    factory.return_value.close.assert_called_once()


@pytest.mark.parametrize("status,stage", [
    pytest.param(429, "探测", id="probe-429"),
    pytest.param(503, "探测", id="probe-5xx"),
])
def test_probe_http_error_carries_code_without_status_text(monkeypatch, cloudflare, status, stage):
    """探测撞非 200 时带 code 归「解盾服务异常」，文案不写状态码，不会被 HTTP 429 规则抢走。"""
    _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM, status=status)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and result.code == "probe_http_error"
    assert "签到失败" in result.message and str(status) not in result.message
    assert "429" not in result.message
    cloudflare.solve_turnstile.assert_not_called()


@pytest.mark.parametrize("mitigated,code,hint", [
    pytest.param("challenge", "submit_challenged", "签到提交被 Cloudflare 挑战"),
    pytest.param(None, "submit_http_error", "签到提交被站点拒绝"),
])
def test_submit_http_error_distinguishes_cloudflare_challenge(monkeypatch, cloudflare, mitigated, code, hint):
    """POST 撞 429：带 cf-mitigated=challenge 报「提交被 Cloudflare 挑战」，否则报提交失败；文案都不含 429。"""
    submit = _response("", status=429)
    submit.headers = {"cf-mitigated": mitigated} if mitigated else {}
    _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)], posts=[submit])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and result.code == code
    assert hint in result.message and "429" not in result.message
    from app.plugins.autosignin.notification import _failure_reason
    assert _failure_reason(result) == "解盾服务异常"


def test_solve_failure_is_visible_with_code(monkeypatch, cloudflare):
    """解盾失败时结果可见并带服务错误码，不提交、不判成功。"""
    cloudflare.solve_turnstile = Mock(return_value=_solved(ok=False, code="unauthorized", retryable=False))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and result.code == "unauthorized" and "失败" in result.message
    factory.return_value.post_res.assert_not_called()


@pytest.mark.parametrize("code,retryable,hint", [
    pytest.param("not_configured", True, "请检查宿主 cfsolve 配置", id="not-configured"),
    pytest.param("unknown_profile", False, "请检查宿主 cfsolve 配置", id="unknown-profile"),
    pytest.param("service_unreachable", True, "解盾服务不可达", id="service-unreachable"),
])
def test_identity_failure_keeps_code_and_specific_reason(monkeypatch, cloudflare, code, retryable, hint):
    """身份查询失败时用带码入口取回错误码：不发探测、不提交，文案说明是配置问题还是服务不可达。"""
    _unavailable_identity(cloudflare, code, retryable)
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and result.code == code
    assert "签到失败，" in result.message and hint in result.message
    assert all(word not in result.message.lower() for word in ("unauthorized", "token", "429", code))
    cloudflare.query_identity.assert_called_once()
    cloudflare.solve_turnstile.assert_not_called()
    # 不建 session：身份都没有就不发探测。
    assert factory.call_count == 1
    factory.return_value.post_res.assert_not_called()


def test_identity_failure_without_coded_facade_reports_configuration(monkeypatch, cloudflare):
    """老宿主门面没有 query_identity 时退回按配置问题报告，仍带 code 以跳过登录回退。"""
    del cloudflare.query_identity
    cloudflare.identity = Mock(return_value=None)
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and result.code == "identity_unavailable"
    assert "请检查宿主 cfsolve 配置" in result.message
    assert factory.call_count == 1


def test_identity_failure_is_not_replaced_by_login_fallback(monkeypatch, cloudflare):
    """经 signin_site 入口：身份查询失败的失败带 code，跳过登录回退，不会被盖成「登录成功，签到未确认」。"""
    _unavailable_identity(cloudflare, "not_configured", True)
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", Mock(return_value=SimpleNamespace(
        get_res=Mock(return_value=_response(_LOGIN + _FORM)), post_res=Mock(), update_cookies=Mock(), close=Mock())))
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(PROXY={}, PROXY_SERVER={}))
    monkeypatch.setattr("app.plugins.autosignin.SiteOper", Mock())
    monkeypatch.setattr(AutoSignIn, "_with_site_ua", lambda self, site: site)
    plugin = object.__new__(AutoSignIn)
    monkeypatch.setattr(plugin, "_AutoSignIn__build_class", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_api_login_preferred", Mock(return_value=False))
    login_result = Mock(return_value=SiteResult("测试站", "登录成功", True, True))
    monkeypatch.setattr(plugin, "_login_result", login_result)

    result = plugin.signin_site({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                 "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})

    assert result.code == "not_configured" and "请检查宿主 cfsolve 配置" in result.message
    assert result.message != "登录成功，签到未确认" and not result.completed
    login_result.assert_not_called()


def test_render_mode_reports_browser_emulation_cannot_submit(monkeypatch, cloudflare):
    """浏览器仿真路径明确提示不能代提交 Turnstile 签到。"""
    browser = Mock(return_value=SimpleNamespace(get_page_source=Mock(return_value=_LOGIN + _FORM)))
    monkeypatch.setattr("app.plugins.autosignin.PlaywrightHelper", browser)
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": True, "proxy": False})
    assert not result.completed
    assert "浏览器仿真不能代提交 Turnstile 签到" in result.message
    cloudflare.identity.assert_not_called()


def test_retryable_failure_is_resent_once(monkeypatch, cloudflare):
    """可重试类失败原样重发一次，第二次成功则继续提交。"""
    cloudflare.solve_turnstile = Mock(side_effect=[
        _solved(ok=False, code="queue_full", retryable=True, retry_with="same_request"), _solved("tok-2")])
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result == SiteResult("测试站", "签到成功", True, True)
    assert cloudflare.solve_turnstile.call_count == 2
    first, second = [call.kwargs for call in cloudflare.solve_turnstile.call_args_list]
    assert first == second
    assert factory.return_value.post_res.call_args.kwargs["data"]["cf_token"] == "tok-2"


def test_retry_exhausted_reports_code_without_submit(monkeypatch, cloudflare):
    """重发一次仍失败时带 code 报失败，不再重发、不提交。"""
    cloudflare.solve_turnstile = Mock(return_value=_solved(ok=False, code="queue_full", retryable=True,
                                                            retry_with="same_request"))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result.code == "queue_full" and not result.completed
    assert cloudflare.solve_turnstile.call_count == 2
    factory.return_value.post_res.assert_not_called()


def test_low_remaining_budget_skips_solve(monkeypatch, cloudflare):
    """剩余预算低于服务端下限时不发起解盾，直接报超时。"""
    ticks = iter([0.0, 200.0])
    monkeypatch.setattr("app.plugins.autosignin.time", SimpleNamespace(monotonic=lambda: next(ticks, 200.0)))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert "超时" in result.message and not result.completed
    cloudflare.solve_turnstile.assert_not_called()
    factory.return_value.post_res.assert_not_called()


def test_solve_timeout_is_capped_by_remaining_budget(monkeypatch, cloudflare):
    """解盾上限取剩余预算与固定上限的较小值。"""
    ticks = iter([0.0, 0.0, 10.0])
    monkeypatch.setattr("app.plugins.autosignin.time", SimpleNamespace(monotonic=lambda: next(ticks, 10.0)))
    _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])
    AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                         "ua": "site-ua", "timeout": 300, "render": False, "proxy": False})
    # 预算 max(90, 300+30)=330，已用 10 s → 剩余 320 s，固定上限 90 s 更小。
    assert cloudflare.solve_turnstile.call_args.kwargs["timeout"] == 90


def test_ua_mismatch_discards_token(monkeypatch, cloudflare):
    """解盾返回的 UA 与查询到的身份不一致时丢弃 token，不提交。"""
    cloudflare.solve_turnstile = Mock(return_value=_solved(user_agent="Other/1.0"))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert not result.completed and "失败" in result.message
    factory.return_value.post_res.assert_not_called()


def test_site_without_turnstile_keeps_generic_behaviour(monkeypatch, cloudflare):
    """未命中 Turnstile 的站点不进入分支：不查身份、不解盾，仍按原逻辑返回「登录成功，签到未确认」。"""
    factory = _requests(monkeypatch, [_response(_LOGIN + '<form action="attendance.php"><input type="submit" value="签到"></form>')])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result == SiteResult("测试站", "登录成功，签到未确认", False, True)
    assert result.code == ""
    cloudflare.identity.assert_not_called()
    cloudflare.solve_turnstile.assert_not_called()
    assert factory.call_count == 1
    factory.return_value.post_res.assert_not_called()


def test_dedicated_handler_result_is_untouched_by_turnstile(monkeypatch, cloudflare):
    """站点专用处理器不经通用路径：其结果原样返回，Turnstile 分支与门面都不参与。"""
    plugin = object.__new__(AutoSignIn)
    handler = Mock(spec=["signin"], return_value=SimpleNamespace(signin=Mock(return_value=(False, "签到失败，验证码错误"))))
    monkeypatch.setattr(plugin, "_AutoSignIn__build_class", Mock(return_value=handler))
    monkeypatch.setattr("app.plugins.autosignin.SiteOper", Mock())
    monkeypatch.setattr(plugin, "_login_result", Mock(return_value=SiteResult("测试站", "登录失败", False)))
    result = plugin.signin_site({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result.success is False and result.code == "" and "验证码错误" in result.message
    cloudflare.identity.assert_not_called()
    cloudflare.solve_turnstile.assert_not_called()


# 脚本显式渲染型：页面无 .cf-turnstile 容器，签到表单由 turnstile.render 字面量挂载 Turnstile。
_EXPLICIT_FORM = ('<form id="frmSignin" action="attendance.php" method="post">'
                  '<input type="hidden" name="csrf_token" value="abc">'
                  '<div id="ts-box"></div>'
                  '<script>turnstile.render("#ts-box", {sitekey: "' + _SITEKEY + '", action: "signin", '
                  'cData: "user-42", "response-field-name": "cf_token"});</script>'
                  '<input type="submit" value="签到"></form>')


def test_explicit_render_site_signs_in_with_render_call_parameters(monkeypatch, cloudflare):
    """显式渲染型端到端：sitekey / action / cdata / 字段名取自渲染调用，解盾显式带全，提交用同一字段名。"""
    page = _LOGIN + _EXPLICIT_FORM
    factory = _requests(monkeypatch, [_response(page), _response(page), _response(_SIGNED)])

    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})

    assert result == SiteResult("测试站", "签到成功", True, True)
    cloudflare.solve_turnstile.assert_called_once()
    kwargs = cloudflare.solve_turnstile.call_args.kwargs
    # 页面里没有容器，服务无从回退读取：sitekey / action / cdata / 字段名必须全部显式传入。
    assert kwargs["sitekey"] == _SITEKEY and kwargs["action"] == "signin" and kwargs["cdata"] == "user-42"
    assert kwargs["response_field_name"] == "cf_token"
    assert cloudflare.solve_turnstile.call_args.args == ("https://pt.example/attendance.php",)
    assert factory.return_value.post_res.call_args.kwargs["url"] == "https://pt.example/attendance.php"
    assert factory.return_value.post_res.call_args.kwargs["data"] == {"csrf_token": "abc", "cf_token": "tok-1"}


# 站点自建 gate：脚本先向接口取 sitekey 再渲染，页面里没有可取的字面量。
_GATE_PAGE = ('<form id="frmSignin" action="attendance.php" method="post">'
              '<input type="hidden" name="csrf_token" value="abc"><div id="ts-box"></div>'
              '<script>$.get("ajax_turnstile.php", function (r) { turnstile.render("#ts-box", {sitekey: r.sitekey}); });</script>'
              '<input type="submit" value="签到"></form>')


@pytest.mark.parametrize("page,reason", [
    pytest.param(_GATE_PAGE, "sitekey 由站点脚本动态下发", id="gate-sitekey-delivered-by-ajax"),
    pytest.param(_EXPLICIT_FORM.replace('sitekey: "' + _SITEKEY + '", ', ""), "取不到 sitekey", id="render-without-sitekey"),
    pytest.param(_EXPLICIT_FORM.replace('"' + _SITEKEY + '"', "SITE_KEY"), "取不到 sitekey", id="render-sitekey-from-variable"),
    pytest.param(_LOGIN + '<form action="attendance.php"><div class="cf-turnstile" data-sitekey="' + _SITEKEY
                 + '" data-response-field="false"></div></form>', "未生成隐藏字段", id="container-hidden-input-disabled"),
])
def test_unsupported_shape_reports_failure_without_solving(monkeypatch, cloudflare, page, reason):
    """形态不支持时带 code 明确报「该站形态暂不支持」：不解盾、不提交，也不会被登录回退盖成「登录成功，签到未确认」。"""
    factory = _requests(monkeypatch, [_response(_LOGIN + page)])

    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})

    assert result.success is False and result.logged_in is False and not result.completed
    assert result.code and result.code.startswith("unsupported_shape")
    assert "签到失败，该站形态暂不支持：" in result.message and reason in result.message
    # 不浪费一次解盾，也不提交；只发了站点 UA 的那一次 GET。
    cloudflare.identity.assert_not_called()
    cloudflare.solve_turnstile.assert_not_called()
    assert factory.call_count == 1
    factory.return_value.post_res.assert_not_called()


def test_unsupported_shape_is_not_replaced_by_login_fallback(monkeypatch, cloudflare):
    """经 signin_site 入口：形态不支持的失败带 code，跳过登录回退，原文案与 code 原样保留。"""
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", Mock(return_value=SimpleNamespace(
        get_res=Mock(return_value=_response(_LOGIN + _GATE_PAGE)), post_res=Mock(), update_cookies=Mock(), close=Mock())))
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(PROXY={}, PROXY_SERVER={}))
    monkeypatch.setattr("app.plugins.autosignin.SiteOper", Mock())
    monkeypatch.setattr(AutoSignIn, "_with_site_ua", lambda self, site: site)
    plugin = object.__new__(AutoSignIn)
    monkeypatch.setattr(plugin, "_AutoSignIn__build_class", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_api_login_preferred", Mock(return_value=False))
    login_result = Mock(return_value=SiteResult("测试站", "登录成功", True, True))
    monkeypatch.setattr(plugin, "_login_result", login_result)

    result = plugin.signin_site({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                 "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})

    assert result.code.startswith("unsupported_shape") and "该站形态暂不支持" in result.message
    assert result.message != "登录成功，签到未确认" and not result.completed
    login_result.assert_not_called()
    cloudflare.solve_turnstile.assert_not_called()


@pytest.mark.parametrize("use_proxy,resolved,expected", [
    pytest.param(False, "direct", {"http": None, "https": None}, id="site-direct-overrides-env-proxy"),
    pytest.param(True, _PROXY, {"http": _PROXY, "https": _PROXY}, id="site-proxy"),
])
def test_probe_proxies_follow_resolved_exit_not_environment(monkeypatch, cloudflare, use_proxy, resolved, expected):
    """站点「不使用代理」时探测与提交必须显式直连，不能被环境代理反转；站点开代理时走解析出的出口。"""
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://env-proxy:3128")
    cloudflare.proxy_url = Mock(return_value=resolved)
    # 解盾服务按同一出口回显（脱敏），出口核对（见 test_solve_result_proxy_host_*）不干扰本用例。
    cloudflare.solve_turnstile = Mock(return_value=_solved(proxy_host="direct" if resolved == "direct" else _PROXY_HOST))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])

    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": use_proxy})

    assert result == SiteResult("测试站", "签到成功", True, True)
    # 探测 / 提交 / 回读共用的那个 session（第二个 RequestUtils 调用）显式带 proxies；直连时是两个 None 而不是缺省。
    probe = factory.call_args_list[1].kwargs
    assert probe["proxies"] == expected


@pytest.mark.parametrize("code,retryable,expected_retry,expected_category", [
    pytest.param("not_configured", True, [], "解盾服务异常", id="not-configured-is-persistent"),
    pytest.param("service_unreachable", True, [1], "解盾服务异常", id="service-unreachable-is-transient"),
])
def test_identity_failure_enters_notification_and_retry_by_class(monkeypatch, cloudflare, code, retryable,
                                                                  expected_retry, expected_category):
    """身份查询失败走完整任务流：通知归「解盾服务异常」，配置类不进重试，不可达进重试。"""
    from datetime import datetime

    from app.plugins.autosignin.notification import build_notification_content

    _unavailable_identity(cloudflare, code, retryable)
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", Mock(return_value=SimpleNamespace(
        get_res=Mock(return_value=_response(_LOGIN + _FORM)), post_res=Mock(), update_cookies=Mock(), close=Mock())))
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(PROXY={}, PROXY_SERVER={}))
    monkeypatch.setattr("app.plugins.autosignin.SiteOper", Mock())
    monkeypatch.setattr(AutoSignIn, "_with_site_ua", lambda self, site: site)
    plugin = object.__new__(AutoSignIn)
    monkeypatch.setattr(plugin, "_AutoSignIn__build_class", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_api_login_preferred", Mock(return_value=False))
    monkeypatch.setattr(plugin, "_login_result", Mock(return_value=SiteResult("测试站", "登录成功", True, True)))
    failure = plugin.signin_site({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert failure.code == code

    # 用该真实结果驱动任务入口，核对重试列表与通知类别。
    plugin._notify, plugin._rich_notify, plugin._clean, plugin._auto_cf, plugin._queue_cnt = True, True, False, 0, 1
    plugin._retry_keyword = "错误|失败"
    for method in ("post_message", "save_data", "update_config", "_clean_history"):
        monkeypatch.setattr(plugin, method, Mock())
    monkeypatch.setattr(plugin, "get_data", Mock(return_value=None))
    monkeypatch.setattr(plugin, "_AutoSignIn__custom_sites", Mock(return_value=[]))
    plugin.eventmanager = SimpleNamespace(send_event=Mock())
    monkeypatch.setattr("app.plugins.autosignin.SitesHelper", lambda: SimpleNamespace(get_indexers=lambda: [{"id": 1, "name": "测试站"}]))
    monkeypatch.setattr(plugin, "signin_site", Mock(return_value=failure))

    plugin._AutoSignIn__do(datetime(2026, 12, 1), "签到", [1])

    saved = next(call.kwargs["value"] for call in plugin.save_data.call_args_list if call.kwargs.get("key") == "签到-2026-12-01")
    assert saved["retry"] == expected_retry
    assert saved["results"]["1"]["code"] == code
    rich = plugin.post_message.call_args.kwargs["rich_content"]
    assert [block.title for block in rich.blocks] == ["登录或访问失败 · 1"]
    assert rich.blocks[0].text == f"{expected_category}：测试站" + (" ↻" if expected_retry else "")


@pytest.mark.parametrize("proxy_host,expected_code,submits", [
    pytest.param("http://proxy.example:8080", "", True, id="matches-without-credentials"),
    pytest.param("", "", True, id="empty-on-old-service-passes"),
    pytest.param("http://other-proxy:8080", "proxy_mismatch", False, id="different-host"),
    pytest.param("http://proxy.example:8443", "proxy_mismatch", False, id="different-port"),
    pytest.param("direct", "proxy_mismatch", False, id="service-went-direct"),
])
def test_solve_result_proxy_host_is_checked_against_resolved_proxy(monkeypatch, cloudflare, proxy_host, expected_code,
                                                                    submits):
    """解盾回显的出口必须与本次解析出的代理（去凭据）一致，否则丢弃 token 不提交；老版服务不回显时放行。"""
    cloudflare.solve_turnstile = Mock(return_value=_solved(proxy_host=proxy_host))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])

    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": True})

    assert result.code == expected_code
    assert factory.return_value.post_res.call_count == (1 if submits else 0)
    if submits:
        assert result == SiteResult("测试站", "签到成功", True, True)
    else:
        assert not result.completed and "代理" in result.message and "proxy_mismatch" not in result.message


def test_direct_site_accepts_direct_echo_and_rejects_proxy_echo(monkeypatch, cloudflare):
    """站点直连时解盾回显 direct 才算出口一致；回显了代理说明服务没按直连走，丢弃 token。"""
    cloudflare.proxy_url = Mock(return_value="direct")
    cloudflare.solve_turnstile = Mock(return_value=_solved(proxy_host="http://proxy.example:8080"))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result.code == "proxy_mismatch" and not result.completed
    factory.return_value.post_res.assert_not_called()

    cloudflare.solve_turnstile = Mock(return_value=_solved(proxy_host="direct"))
    factory = _requests(monkeypatch, [_response(_LOGIN + _FORM), _response(_LOGIN + _FORM), _response(_SIGNED)])
    result = AutoSignIn._AutoSignIn__signin_base({"name": "测试站", "url": "https://pt.example/", "cookie": "uid=1",
                                                  "ua": "site-ua", "timeout": 60, "render": False, "proxy": False})
    assert result == SiteResult("测试站", "签到成功", True, True)
    assert factory.return_value.post_res.call_count == 1


def test_proxy_mismatch_is_persistent_and_goes_to_solve_service_category():
    """出口不一致是持久类：不进重试；通知归「解盾服务异常」。重试列表的真实分流由 test_failure_categories 覆盖。"""
    from app.plugins.autosignin.notification import build_notification_content
    from app.plugins.autosignin.result import solve_failure_is_transient

    assert solve_failure_is_transient("proxy_mismatch") is False
    failure = SiteResult("测试站", "签到失败，Turnstile 解盾出口与本次请求的代理不一致，已丢弃解盾结果", False, code="proxy_mismatch")
    content = build_notification_content("2026-12-01", "签到", [failure], 1, [], [1])
    assert [(block.title, block.text) for block in content.blocks] == [("登录或访问失败 · 1", "解盾服务异常：测试站")]
