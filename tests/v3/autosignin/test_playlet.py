"""PlayLet 签到：NexusPHP 图片验证码表单定位、OCR、提交与换图重试。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.sites.nexuscaptcha import PlayLet
from ruamel.yaml import CommentedMap

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SITE = CommentedMap(name="PlayLet", url="https://playlet.cc/", cookie="c_secure_pass=x", ua="MoviePilot-Test",
                     proxy=False, render=False, timeout=15)
_IMAGE_URL = "https://playlet.cc/image.php?action=regimage&imagehash=a3dcb2a4d5cc827b8261415d51b0c649&secret="
_HASH = "a3dcb2a4d5cc827b8261415d51b0c649"


def _page(name):
    return (_FIXTURES / name).read_text()


def _response(text, status=200, cookies=None):
    return SimpleNamespace(status_code=status, text=text, content=text.encode(), cookies=cookies or {})


def _requests(get_res, post_res):
    factory = Mock(return_value=SimpleNamespace(get_res=get_res, post_res=post_res))
    return factory


def test_domain_selects_special_handler():
    plugin = object.__new__(AutoSignIn)
    plugin._site_schema = [PlayLet]
    assert plugin._AutoSignIn__build_class("https://playlet.cc/") is PlayLet


@pytest.mark.parametrize("url", ["https://other.example/", "https://playlet.cc.example.com/"])
def test_unrelated_domain_does_not_match(url):
    assert PlayLet.match(url) is False


def test_base_class_is_not_a_handler():
    """基类没有站点地址，不能被分派到任何站点。"""
    from app.plugins.autosignin.sites.nexuscaptcha import _NexusCaptcha
    assert _NexusCaptcha.match("https://playlet.cc/") is False


def test_captcha_form_is_located_with_image_and_hash():
    form = PlayLet._captcha_form(_page("playlet_captcha_form.html"), "https://playlet.cc/attendance.php")
    assert form == (_IMAGE_URL, _HASH, {})
    assert PlayLet._captcha_form(_page("playlet_signed_page.html"), "https://playlet.cc/attendance.php") is None


def test_reads_form_ocrs_submits_and_confirms_success():
    """取表单 → OCR → 带 imagehash/imagestring POST → 响应页确认签到成功。"""
    get_res = Mock(return_value=_response(_page("playlet_captcha_form.html"), cookies={"c_lang": "en"}))
    post_res = Mock(return_value=_response(_page("playlet_signed_page.html")))
    factory = _requests(get_res, post_res)
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", factory), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr:
        ocr.return_value.get_captcha_text.return_value = "r92462"
        assert PlayLet().signin(_SITE) == (True, "签到成功，这是您的第 10 次签到，已连续签到 1 天，本次签到获得 20 个魔力值")
    ocr.return_value.get_captcha_text.assert_called_once_with(
        image_url=_IMAGE_URL, cookie=_SITE["cookie"], ua="MoviePilot-Test")
    assert post_res.call_args.kwargs["url"] == "https://playlet.cc/attendance.php"
    assert post_res.call_args.kwargs["data"] == {"imagehash": _HASH, "imagestring": "r92462"}
    # 表单页下发的 cookie 合并进提交用的 Cookie 串，用户配置不改；referer 指向签到页。
    request_kwargs = factory.call_args.kwargs
    assert request_kwargs["referer"] == "https://playlet.cc/attendance.php"
    assert "c_lang=en" in request_kwargs["cookies"]
    assert _SITE["cookie"] in request_kwargs["cookies"]


def test_already_signed_page_does_not_ocr_or_submit():
    get_res = Mock(return_value=_response(_page("playlet_signed_page.html")))
    post_res = Mock()
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", _requests(get_res, post_res)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr:
        assert PlayLet().signin(_SITE) == (True, "签到成功")
    ocr.assert_not_called()
    post_res.assert_not_called()


def test_wrong_captcha_refetches_form_and_resubmits():
    """验证码错误：重新取表单（新 imagehash）再提交一次，第二次成功。"""
    get_res = Mock(side_effect=[_response(_page("playlet_captcha_form.html")), _response(_page("playlet_captcha_form.html"))])
    post_res = Mock(side_effect=[_response('<h2 align="left">签到</h2><p>验证码错误</p>' + _page("playlet_captcha_form.html")[2000:2100]),
                                 _response(_page("playlet_signed_page.html"))])
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", _requests(get_res, post_res)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr, \
            patch("app.plugins.autosignin.sites.nexuscaptcha.time.sleep"):
        ocr.return_value.get_captcha_text.side_effect = ["aaaaaa", "bbbbbb"]
        assert PlayLet().signin(_SITE)[0] is True
    assert post_res.call_count == 2
    assert [c.kwargs["data"]["imagestring"] for c in post_res.call_args_list] == ["aaaaaa", "bbbbbb"]


def test_ocr_failure_is_bounded_and_reported():
    """识别不出六位：同一图最多四次、换图后总计不超过上限，最终报未获取到验证码。"""
    get_res = Mock(return_value=_response(_page("playlet_captcha_form.html")))
    post_res = Mock()
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", _requests(get_res, post_res)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr, \
            patch("app.plugins.autosignin.sites.nexuscaptcha.time.sleep"):
        ocr.return_value.get_captcha_text.return_value = ""
        assert PlayLet().signin(_SITE) == (False, "签到失败：未获取到验证码")
    from app.plugins.autosignin.sites.nexuscaptcha import MAX_CAPTCHA_CALLS
    assert ocr.return_value.get_captcha_text.call_count == MAX_CAPTCHA_CALLS
    post_res.assert_not_called()


@pytest.mark.parametrize(("page", "status", "message"), [
    ("", 200, "签到失败，站点返回空页面"),
    ("<html>Just a moment...</html>", 403, "签到失败，状态码：403！"),
    ('<a href="login.php">登录</a>', 200, "签到失败，Cookie已失效"),
    ('<a href="logout.php">退出</a><h2>签到</h2>', 200, "签到失败，签到页面未找到验证码表单"),
    ('<form><input type="password"></form>', 200, "签到失败，未识别到登录状态"),
])
def test_page_level_failures(page, status, message):
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", _requests(Mock(return_value=_response(page, status=status)), Mock())), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)):
        assert PlayLet().signin(_SITE) == (False, message)


def test_submit_failure_without_captcha_hint_does_not_retry():
    """提交被拒且响应不含验证码提示：不换图重试，原样报出。"""
    post_res = Mock(return_value=_response("<h2>签到</h2><p>今日签到名额已满</p>"))
    factory = _requests(Mock(return_value=_response(_page("playlet_captcha_form.html"))), post_res)
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", factory), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr:
        ocr.return_value.get_captcha_text.return_value = "abc123"
        state, message = PlayLet().signin(_SITE)
    assert state is False and "今日签到名额已满" in message
    assert post_res.call_count == 1


def test_render_mode_is_rejected_before_any_request():
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils") as factory:
        assert PlayLet().signin(CommentedMap(name="PlayLet", url="https://playlet.cc/", cookie="x", render=True)) == \
            (False, "签到失败，浏览器仿真不能代识别验证码，请关闭该站点浏览器仿真")
    factory.assert_not_called()
