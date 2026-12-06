"""萝莉（mua.xloli.cc）签到：NexusPHP 容器型 Turnstile 表单与「哇哦，签到成功啦！」回执，走通用 Turnstile 分支。"""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from ruamel.yaml import CommentedMap

from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.result import SiteResult, detect_turnstile_shape, has_signin_evidence, page_summary

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SITEKEY = "0x4AAAAAACHmGE6n1cuitmf9"
_URL = "https://mua.xloli.cc/attendance.php"
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/158.0.0.0 Safari/537.36"
_PROXY = "http://proxy.example:8080"
_SITE = CommentedMap(name="萝莉", url="https://mua.xloli.cc/", cookie="c_secure_uid=1; c_secure_pass=x",
                     ua="site-ua", timeout=60, render=False, proxy=False)


def _page(name):
    return (_FIXTURES / name).read_text()


def _response(text="", status=200, url=_URL):
    """构造带最终地址与 Cookie 接口的站点响应，模拟重定向后的 res.url。"""
    return SimpleNamespace(status_code=status, text=text, content=text.encode(), url=url,
                           cookies=SimpleNamespace(get_dict=lambda: {}))


def _solved(token="tok-1", ok=True, code="", retryable=False, retry_with="none", user_agent=_UA,
            proxy_host="direct"):
    """按宿主门面的 CfSolveResult 形状构造解盾结果。"""
    return SimpleNamespace(ok=ok, code=code, retryable=retryable, retry_with=retry_with, request_id="req-1",
                           proxy_host=proxy_host, user_agent=user_agent,
                           turnstile=SimpleNamespace(token=token, response_field_name="cf-turnstile-response"))


@pytest.fixture
def cloudflare(monkeypatch):
    """注入最小 app.sdk.cloudflare 假门面，直连出口，解盾成功返回 token。"""
    facade = ModuleType("app.sdk.cloudflare")
    facade.identity = Mock(return_value=SimpleNamespace(profile="chrome-158-windows", user_agent=_UA))
    facade.query_identity = Mock(return_value=SimpleNamespace(ok=True, code="", retryable=False, user_agent=_UA))
    facade.proxy_url = Mock(return_value="direct")
    facade.solve_turnstile = Mock(return_value=_solved())
    facade.solve_clearance = Mock()
    monkeypatch.setitem(__import__("sys").modules, "app.sdk.cloudflare", facade)
    return facade


def _requests(monkeypatch, pages, posts=None):
    """用同一实例回放 GET 序列并记录 POST，模拟 RequestUtils 的 session 模式。"""
    instance = SimpleNamespace(get_res=Mock(side_effect=pages),
                               post_res=Mock(side_effect=posts) if posts else Mock(return_value=_response("<html>ok</html>")),
                               update_cookies=Mock(), close=Mock())
    factory = Mock(return_value=instance)
    monkeypatch.setattr("app.plugins.autosignin.RequestUtils", factory)
    monkeypatch.setattr("app.plugins.autosignin.settings", SimpleNamespace(PROXY={}, PROXY_SERVER={}))
    return factory


def test_real_form_page_is_container_turnstile_without_signin_evidence():
    """真实签到页：已登录、表单内是带 sitekey 的容器型 Turnstile，页面本身不构成当天签到凭据。"""
    page = _page("xloli_turnstile_form.html")
    detection = detect_turnstile_shape(page, _URL)
    assert detection.form.sitekey == _SITEKEY
    assert detection.form.form_action == _URL
    assert detection.form.response_field == "cf-turnstile-response"
    assert detection.form.hidden_inputs == {} and detection.code == ""
    assert has_signin_evidence(page) is False
    summary = page_summary(page, 200, _URL)
    assert "title=xloli :: 签到 - Powered by NexusPHP" in summary
    assert "cf_turnstile=yes" in summary and "login_ev=yes" in summary and "captcha_img=0" in summary


def test_real_signed_page_confirms_today():
    """真实签到回执页：「哇哦，签到成功啦！」「这是您签到的第 N 次」确认当天签到。"""
    assert has_signin_evidence(_page("xloli_signed_page.html")) is True
    assert "cf_turnstile=no" in page_summary(_page("xloli_signed_page.html"), 200, _URL)


@pytest.mark.parametrize("text", [
    "这是您签到的第 408 次，已经连续签到 1 天啦！",
    "這是您簽到的第 408 次",
    "这是你签到过的第 3 次",
])
def test_receipt_sentence_confirms_signin(text):
    """NexusPHP 签到回执句式确认当天签到，兼容繁体与「签到过」写法。"""
    assert has_signin_evidence(f'<a href="logout.php">退出</a><p>{text}</p>') is True


def test_calendar_legend_and_rules_do_not_confirm_signin():
    """日历说明、补签规则与排名文案不是当天签到凭据。"""
    rules = ('<a href="logout.php">退出</a><h2>签到</h2><form method="post" action="attendance.php">'
             '<input type="submit" value="立即签到" class="btn"></form>'
             "<ul><li>每次连续签到都能额外得到 1 魔法值，一直到 100 哦。</li>"
             "<li>连续签到第 30 天，额外获得 520 魔法值！</li></ul>")
    assert has_signin_evidence(rules) is False


def test_xloli_signs_in_through_generic_turnstile_branch(monkeypatch, cloudflare):
    """端到端：首页 GET 读到容器页 → 解盾 → 携 cf-turnstile-response 提交 → 响应页回执确认成功。"""
    # 首次 GET 读到表单页；探测 GET 用解盾身份重读；提交后回读 GET 确认回执。
    factory = _requests(monkeypatch, [_response(_page("xloli_turnstile_form.html")),
                                      _response(_page("xloli_turnstile_form.html")),
                                      _response(_page("xloli_signed_page.html"))],
                        posts=[_response(_page("xloli_signed_page.html"))])
    result = AutoSignIn._AutoSignIn__signin_base(_SITE)
    assert result == SiteResult("萝莉", "签到成功", True, True)
    cloudflare.solve_turnstile.assert_called_once()
    kwargs = cloudflare.solve_turnstile.call_args.kwargs
    assert kwargs["sitekey"] == _SITEKEY and kwargs["action"] is None and kwargs["cdata"] is None
    assert kwargs["response_field_name"] == "cf-turnstile-response"
    assert cloudflare.solve_turnstile.call_args.args == (_URL,)
    post = factory.return_value.post_res.call_args.kwargs
    assert post["url"] == _URL and post["data"] == {"cf-turnstile-response": "tok-1"}
    # 回读确认：POST 后同一 session 再 GET 一次签到页确认回执，并关闭会话。
    assert [call.kwargs["url"] for call in factory.return_value.get_res.call_args_list] == [_URL] * 3
    factory.return_value.close.assert_called_once()


def test_xloli_already_signed_skips_solving(monkeypatch, cloudflare):
    """当天已签到时首次 GET 即确认，不解盾、不提交。"""
    factory = _requests(monkeypatch, [_response(_page("xloli_signed_page.html"))])
    assert AutoSignIn._AutoSignIn__signin_base(_SITE) == SiteResult("萝莉", "签到成功", True, True)
    cloudflare.solve_turnstile.assert_not_called()
    factory.return_value.post_res.assert_not_called()


def test_xloli_submit_without_receipt_is_not_success(monkeypatch, cloudflare):
    """提交后站点仍返回表单页（如 token 被拒）时不判成功，带 confirm_failed 归「解盾服务异常」。"""
    page = _page("xloli_turnstile_form.html")
    _requests(monkeypatch, [_response(page), _response(page), _response(page)])
    result = AutoSignIn._AutoSignIn__signin_base(_SITE)
    assert result.success is False and result.code == "confirm_failed"
    assert result.message == "签到失败，提交后未确认到签到成功状态"
    from app.plugins.autosignin.notification import _failure_reason
    assert _failure_reason(result) == "解盾服务异常"
