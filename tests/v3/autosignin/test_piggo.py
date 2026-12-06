"""猪猪网页签到：Token 换签名密钥、HMAC 请求签名、当日状态查询与需要人机验证时的明确失败。"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from requests import Response
from ruamel.yaml import CommentedMap

import app.plugins.autosignin.sites.piggo as piggo
from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.notification import _failure_reason
from app.plugins.autosignin.result import SiteResult
from app.plugins.autosignin.sites.piggo import Piggo

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SIGN = "944e20ddc21f8934672cd507d50e33e9e913f1f6cc0aeb2a7f07d96c87dec5e0"
_API = "https://piggo.me/v1/web"
_SIGN_URL = f"{_API}/auth/sign"
_CALENDAR_URL = f"{_API}/calendar"
_ATTENDANCE_URL = f"{_API}/calendar/attendance"


def _site(**changes) -> CommentedMap:
    """只含虚构登录态与网络配置的站点。"""
    site = CommentedMap({"name": "猪猪", "url": "https://piggo.me/", "token": "header.payload.signature", "apikey": "",
                         "ua": "Piggo-Test", "timeout": 20, "proxy": True})
    site.update(changes)
    return site


def _response(payload, status=200) -> Response:
    response = Response()
    response.status_code = status
    response._content = (json.dumps(payload, ensure_ascii=False) if not isinstance(payload, str) else payload).encode()
    response.encoding = "utf-8"
    return response


def _calendar(name):
    return json.loads((_FIXTURES / name).read_text())


@pytest.fixture
def api(monkeypatch):
    """auth/sign、calendar、attendance 全部由替身回放，不访问真实站点。"""
    monkeypatch.setattr(piggo, "settings", SimpleNamespace(PROXY={"https": "proxy"}))
    responses = {
        _SIGN_URL: _response({"code": 0, "data": {"sign": _SIGN, "online": True}, "msg": "ok"}),
        _CALENDAR_URL: _response(_calendar("piggo_calendar_before.json")),
        _ATTENDANCE_URL: _response(_calendar("piggo_calendar_after.json")),
    }
    client = Mock()
    client.get_res.side_effect = lambda url, **kwargs: responses[url]
    client.post_res.side_effect = lambda url, **kwargs: responses[url]
    factory = Mock(return_value=client)
    monkeypatch.setattr(piggo, "RequestUtils", factory)
    fixed = SimpleNamespace(time=lambda: 1796536476.0, token_hex=lambda n: "73bc0b8924fa7b664d339d2052bdb2ae")
    monkeypatch.setattr(piggo, "time", fixed)
    monkeypatch.setattr(piggo, "secrets", fixed)
    return SimpleNamespace(responses=responses, client=client, factory=factory)


def _headers(call):
    return call.kwargs["headers"]


def test_hmac_matches_captured_browser_requests():
    """签名算法与浏览器抓包一致：抓包里 attendance POST 的 X-Spa-Hmac 逐字复现。"""
    # piggo.me.har 第 14 条：POST /v1/web/calendar/attendance，ts=1796536476，nonce=73bc0b8924fa7b664d339d2052bdb2ae
    assert Piggo._spa_hmac(_SIGN, "post", "/v1/web/calendar/attendance", "1796536476",
                           "73bc0b8924fa7b664d339d2052bdb2ae") == "f11dec9bebfd7da6684fc18f787bdaa24a3c8162e7367306794496f5c964d0b8"
    # 同一抓包的 GET /v1/web/me
    assert Piggo._spa_hmac(_SIGN, "GET", "/v1/web/me", "1796536414",
                           "605c5e788b043a246cd9756e8a96833d") == "4ce67b86e30c71c60cbe0d58abc549fb72aaa5ca181718653e7039ebe02021a4"
    # 查询串、首尾斜杠与大小写不参与签名
    assert (Piggo._spa_hmac(_SIGN, "get", "/V1/Web/Calendar/?year=2026&month=12", "1", "a")
            == Piggo._spa_hmac(_SIGN, "GET", "v1/web/calendar", "1", "a"))


def test_signin_signs_requests_and_confirms_from_calendar(api):
    """auth/sign 免签名换密钥，之后 calendar 与 attendance 都带 HMAC；以响应日历的当日状态确认。"""
    assert Piggo().signin(_site()) == (True, "签到成功，获得 10 魔力，连续 1 天")
    assert api.client.get_res.call_args_list[0].kwargs["url"] == _SIGN_URL
    calendar = api.client.get_res.call_args_list[1].kwargs
    assert calendar["url"] == _CALENDAR_URL and calendar["params"] is None
    # 签到日期取站点日历返回的 today，不依赖宿主本地日期。
    post = api.client.post_res.call_args.kwargs
    assert post["url"] == _ATTENDANCE_URL and post["json"] == {"ymd": "2026-12-06"}

    sign_headers, calendar_headers, post_headers = [_headers(c) for c in api.factory.call_args_list]
    common = {"Accept": "application/json", "Authorization": "Bearer header.payload.signature",
              "Content-Type": "application/json", "X-Requested-With": "XMLHttpRequest", "ts": "1796536476",
              "version": "1.0.0", "webversion": "1", "User-Agent": "Piggo-Test",
              "visitorid": piggo.hashlib.sha256(b"header.payload.signature").hexdigest()[:32]}
    assert sign_headers == common
    assert calendar_headers == {**common, "X-Spa-Nonce": "73bc0b8924fa7b664d339d2052bdb2ae",
                                "X-Spa-Hmac": piggo.Piggo._spa_hmac(_SIGN, "get", "/v1/web/calendar", "1796536476",
                                                                     "73bc0b8924fa7b664d339d2052bdb2ae")}
    assert post_headers["X-Spa-Hmac"] == piggo.Piggo._spa_hmac(_SIGN, "post", "/v1/web/calendar/attendance", "1796536476",
                                                                "73bc0b8924fa7b664d339d2052bdb2ae")
    options = api.factory.call_args.kwargs
    assert options == {"cookies": "", "headers": post_headers, "timeout": 20, "proxies": {"https": "proxy"}}


def test_checked_in_today_skips_attendance_request(api):
    """日历已确认今天签到时不提交签到接口，避免触发人机验证。"""
    api.responses[_CALENDAR_URL] = _response(_calendar("piggo_calendar_after.json"))
    assert Piggo().signin(_site()) == (True, "签到成功，今日已签到，连续 1 天")
    api.client.post_res.assert_not_called()


def test_bearer_prefix_in_token_field_is_stripped(api):
    """Token 字段误带 Bearer 前缀时只拼一次。"""
    Piggo().signin(_site(token="Bearer header.payload.signature"))
    assert _headers(api.factory.call_args_list[0])["Authorization"] == "Bearer header.payload.signature"


def test_missing_token_explains_token_is_required(api):
    """未配置 Token 时不请求；API Key 不能用于网页签到，文案归「站点配置缺失」。"""
    message = Piggo().signin(_site(token="", apikey="lab-token"))[1]
    assert message == "签到失败，未配置站点Token（需填写浏览器登录态 Bearer Token，API Key 不能用于签到）"
    assert _failure_reason(SiteResult("猪猪", message, False)) == "站点配置缺失"
    api.factory.assert_not_called()


def test_expired_token_reports_relogin(api):
    """auth/sign 返回 401 即 Token 失效，不再继续签到。"""
    api.responses[_SIGN_URL] = _response({"code": 401, "msg": "未登录"}, status=401)
    assert Piggo().signin(_site()) == (False, "签到失败，Token登录态已失效，请重新登录站点后更新Token")
    assert api.client.get_res.call_count == 1


def test_sign_without_key_fails(api):
    """签名密钥缺失或格式异常时不猜测，明确失败。"""
    for payload in ({"code": 0, "data": {}, "msg": "ok"}, {"code": 0, "data": {"sign": "short"}, "msg": "ok"},
                    {"code": 403, "msg": "没有权限访问该页面，已记录本次操作！"}):
        api.responses[_SIGN_URL] = _response(payload)
        state, message = Piggo().signin(_site())
        assert state is False and message.startswith("签到失败，")
    api.responses[_SIGN_URL] = _response({"code": 403, "msg": "没有权限访问该页面，已记录本次操作！"})
    assert Piggo().signin(_site())[1] == "签到失败，没有权限访问该页面，已记录本次操作！"


def test_captcha_required_reports_unsupported_clearly(api):
    """首次签到被站点要求 Turnstile：明确报不支持并归「验证码」类，不重试、不判成功。"""
    api.responses[_ATTENDANCE_URL] = _response({"code": 422, "data": {"message": "请完成人机验证", "need_captcha": True,
                                                                       "site_captcha": True}, "msg": "请完成人机验证"},
                                                status=422)
    result = Piggo().signin(_site())
    assert result[0] is False and "人机验证" in result[1] and "暂不支持" in result[1]
    assert _failure_reason(SiteResult("猪猪", result[1], False)) == "验证码获取或校验失败"
    api.client.post_res.assert_called_once()


def test_rate_limit_and_http_errors_keep_status(api):
    """限流、5xx 与业务错误分别保留原因。"""
    api.responses[_CALENDAR_URL] = _response({"code": 429}, status=429)
    assert Piggo().signin(_site())[1] == "签到失败，站点限流：HTTP 429，请稍后重试"
    api.responses[_CALENDAR_URL] = _response({}, status=503)
    assert Piggo().signin(_site())[1] == "签到失败，签到状态接口状态码：503！"
    api.responses[_CALENDAR_URL] = _response({"code": 500, "msg": "系统维护中"})
    assert Piggo().signin(_site())[1] == "签到失败，系统维护中"


def test_network_error_is_not_cookie_invalid(api):
    """连接失败不能伪装成 Token 失效。"""
    api.client.get_res.side_effect = ConnectionError("boom")
    state, message = Piggo().signin(_site())
    assert state is False and message == "签到失败，无法连接站点网页接口"
    assert "Token" not in message


def test_missing_site_date_fails_without_attendance(api):
    """日历没有返回站点日期时不猜日期、不提交签到。"""
    payload = _calendar("piggo_calendar_before.json")
    payload["data"].pop("today")
    api.responses[_CALENDAR_URL] = _response(payload)
    assert Piggo().signin(_site()) == (False, "签到失败，签到状态接口未返回站点日期")
    api.client.post_res.assert_not_called()


def test_unconfirmed_attendance_is_not_success(api):
    """签到接口返回的日历当日仍非 checked 时不判成功。"""
    api.responses[_ATTENDANCE_URL] = _response(_calendar("piggo_calendar_before.json"))
    assert Piggo().signin(_site()) == (False, "签到失败，签到接口未确认签到结果")


@pytest.mark.parametrize("url, matched", [
    ("https://piggo.me/", True), ("https://piggo.me", True), ("https://www.piggo.me/", True),
    ("https://api.piggo.me/", True), ("https://piggo.me.example.com/", False), ("https://other.me/", False),
])
def test_match_site_domain(url, matched):
    """按主域匹配猪猪（含子域），相近域名不接手。"""
    assert Piggo.match(url) is matched


def test_handler_dispatch_prefers_token_and_keeps_api_key_login():
    """配置 Token 走专用签到；仅 API Key 时交由宿主实验室接口确认登录。"""
    plugin = object.__new__(AutoSignIn)
    plugin._site_schema = [Piggo]
    assert plugin._AutoSignIn__build_class("https://piggo.me/") is Piggo
    assert Piggo.signin_is_login is True and Piggo.signin_session_field == "token"
    assert plugin._api_login_preferred(_site(token="", apikey="lab-token"), Piggo, "signin") is True
    assert plugin._api_login_preferred(_site(), Piggo, "signin") is False
