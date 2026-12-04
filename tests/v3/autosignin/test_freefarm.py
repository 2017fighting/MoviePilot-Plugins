"""自由农场签到：滑动认证门控识别、换 cookie、过门控后 GET 即签到。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.result import detect_slide_gate, slide_gate_token_url
from app.plugins.autosignin.sites.freefarm import FreeFarm
from ruamel.yaml import CommentedMap

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SITE = CommentedMap(name="自由农场", url="https://pt.0ff.cc/", cookie="c_secure_pass=x", ua="MoviePilot-Test",
                     proxy=False, render=False, timeout=15)
_COOKIE = "51297a77cb1b9e3dee8481e8881be726"
_TOKEN_URL = "https://pt.0ff.cc/set_access_token-51297a77cb1b9e3dee8481e8881be726-211e6e5a13ad3b0445be50bc6d8b76aa-YWNs-562+5Yiw-"


def _page(name):
    return (_FIXTURES / name).read_text()


def _response(text, status=200, cookies=None):
    return SimpleNamespace(status_code=status, text=text, content=text.encode(), cookies=cookies or {})


def _session(get_res, post_res=None):
    session = SimpleNamespace(get_res=get_res, post_res=post_res or Mock(), close=Mock())
    return Mock(return_value=session)


def test_domain_selects_special_handler():
    plugin = object.__new__(AutoSignIn)
    plugin._site_schema = [FreeFarm]
    assert plugin._AutoSignIn__build_class("https://pt.0ff.cc/") is FreeFarm


@pytest.mark.parametrize("url", ["https://other.example/", "https://0ff.cc.example.com/", "https://pt.0ff.cc.evil.com/"])
def test_unrelated_domain_does_not_match(url):
    assert FreeFarm.match(url) is False


def test_gate_detection_requires_title_marker_and_script():
    """门控页要同时有标题、拖动容器与脚本地址；普通签到页不是门控。"""
    gate = _page("freefarm_slide_gate.html")
    assert detect_slide_gate(gate) == "/slide_check_6e7e92e7e41effcf9ef60e2c9df12272-YWNs-562+5Yiw-.js"
    assert detect_slide_gate(gate.replace("滑动认证", "签到")) is None
    assert detect_slide_gate(gate.replace('id="dragContainer"', 'id="x"')) is None
    assert detect_slide_gate(gate.replace("<script ", "<div ")) is None
    assert detect_slide_gate(_page("freefarm_signed_page.html")) is None
    assert detect_slide_gate("") is None


def test_token_url_and_cookie_name_come_from_gate_script():
    """换 cookie 地址与 cookie 名从门控脚本里取；相对地址按门控页补全。"""
    url, name = slide_gate_token_url(_page("freefarm_slide_check.js"), "https://pt.0ff.cc/attendance.php")
    assert url == _TOKEN_URL and name == _COOKIE
    url, name = slide_gate_token_url('xhr.open("GET", "/set_access_token-abc123-def456", true);', "https://pt.0ff.cc/x/")
    assert url == "https://pt.0ff.cc/set_access_token-abc123-def456" and name == "abc123"
    assert slide_gate_token_url("var x = 1;", "https://pt.0ff.cc/") == (None, None)


def test_passes_gate_then_signs_in_on_same_session():
    """门控 → 取脚本 → 换 cookie → 重访签到页，全程同一会话，GET 即签到。"""
    get_res = Mock(side_effect=[
        _response(_page("freefarm_slide_gate.html")),
        _response(_page("freefarm_slide_check.js")),
        _response("", cookies={_COOKIE: "tok"}),
        _response(_page("freefarm_signed_page.html")),
    ])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)) as factory, \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (True, "签到成功")
    assert factory.call_args.kwargs["use_session"] is True
    assert [c.kwargs["url"] for c in get_res.call_args_list] == [
        "https://pt.0ff.cc/attendance.php",
        "https://pt.0ff.cc/slide_check_6e7e92e7e41effcf9ef60e2c9df12272-YWNs-562+5Yiw-.js",
        _TOKEN_URL,
        "https://pt.0ff.cc/attendance.php",
    ]
    factory.return_value.post_res.assert_not_called()
    factory.return_value.close.assert_called_once()


def test_no_gate_page_signs_in_directly():
    """没有门控时签到页只有一次 GET。"""
    get_res = Mock(side_effect=[_response(_page("freefarm_signed_page.html"))])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (True, "签到成功")
    assert get_res.call_count == 1


@pytest.mark.parametrize(("script_body", "message"), [
    ("", "签到失败，滑动认证形态已变化，暂不支持"),
    ("window.onload = function () { drag(); };", "签到失败，滑动认证形态已变化，暂不支持"),
])
def test_gate_script_without_token_url_reports_shape_change(script_body, message):
    """门控脚本取不到换 cookie 地址：明确报形态变化，不重试、不猜测。"""
    get_res = Mock(side_effect=[_response(_page("freefarm_slide_gate.html")), _response(script_body)])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (False, message)
    assert get_res.call_count == 2


def test_gate_script_unreachable_reports_shape_change():
    get_res = Mock(side_effect=[_response(_page("freefarm_slide_gate.html")), None])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (False, "签到失败，滑动认证形态已变化，暂不支持")


@pytest.mark.parametrize("token_status", [None, 403, 500])
def test_token_request_failure_is_retryable_message(token_status):
    """换 cookie 请求失败按「稍后重试」报，不归形态变化。"""
    token_res = None if token_status is None else _response("", status=token_status)
    get_res = Mock(side_effect=[_response(_page("freefarm_slide_gate.html")), _response(_page("freefarm_slide_check.js")), token_res])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (False, "签到失败，滑动认证未通过，请稍后重试")


def test_gate_persists_after_token_reports_shape_change():
    """换 cookie 后仍是门控页：换 cookie 地址没生效，报形态变化而不是死循环。"""
    get_res = Mock(side_effect=[
        _response(_page("freefarm_slide_gate.html")), _response(_page("freefarm_slide_check.js")),
        _response("", cookies={}), _response(_page("freefarm_slide_gate.html")),
    ])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (False, "签到失败，滑动认证形态已变化，暂不支持")
    assert get_res.call_count == 4


def test_render_mode_is_rejected_before_any_request():
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils") as factory:
        assert FreeFarm().signin(CommentedMap(name="自由农场", url="https://pt.0ff.cc/", cookie="x", render=True)) == \
            (False, "签到失败，浏览器仿真不能代过滑动认证，请关闭该站点浏览器仿真")
    factory.assert_not_called()


@pytest.mark.parametrize(("page", "status", "message"), [
    ("<html>Just a moment...</html>", 403, "签到失败，状态码：403！"),
    ('<a href="login.php">登录</a>', 200, "签到失败，Cookie已失效"),
    ('<a href="logout.php">退出</a><h2>签到</h2><form><input type="submit" value="签到"></form>', 200,
     "签到失败，签到页面未返回结果文案"),
])
def test_transport_login_and_unconfirmed_pages(page, status, message):
    """已登录但没有完成文案按未确认失败；登录页与 HTTP 错误各归其类。"""
    get_res = Mock(side_effect=[_response(page, status=status)])
    with patch("app.plugins.autosignin.sites.freefarm.RequestUtils", _session(get_res)), \
            patch("app.plugins.autosignin.sites.freefarm.settings", SimpleNamespace(PROXY=None)):
        assert FreeFarm().signin(_SITE) == (False, message)
