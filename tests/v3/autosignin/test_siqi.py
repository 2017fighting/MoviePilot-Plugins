"""思齐（si-qi.xyz）签到：NexusPHP 图片验证码表单，答案内联在签到页脚本里，取不到才回退 OCR。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.result import has_signin_evidence
from app.plugins.autosignin.sites.nexuscaptcha import _NexusCaptcha
from app.plugins.autosignin.sites.siqi import SiQi
from ruamel.yaml import CommentedMap

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SITE = CommentedMap(name="思齐", url="https://si-qi.xyz/", cookie="c_secure_pass=c_secure_pass=x",
                     ua="MoviePilot-Test", proxy=False, render=False, timeout=15)
_IMAGE_URL = "https://si-qi.xyz/image.php?action=regimage&imagehash=07e29046386f2e6c20e40ebd0c1c9259&secret="
_HASH = "07e29046386f2e6c20e40ebd0c1c9259"
_INLINE = "EB4PH3"


def _page(name):
    return (_FIXTURES / name).read_text()


def _response(text, status=200, cookies=None):
    return SimpleNamespace(status_code=status, text=text, content=text.encode(), cookies=cookies or {})


def _requests(get_res, post_res):
    return Mock(return_value=SimpleNamespace(get_res=get_res, post_res=post_res))


def _signin(page_html, post_html, ocr_text=None):
    """回放一次签到：GET 表单页、POST 结果页，OCR 返回给定值或断言不被调用。"""
    get_res = Mock(return_value=_response(page_html, cookies={"c_secure_uid": "1"}))
    post_res = Mock(return_value=_response(post_html))
    factory = _requests(get_res, post_res)
    with patch("app.plugins.autosignin.sites.nexuscaptcha.RequestUtils", factory), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.settings", SimpleNamespace(PROXY=None)), \
            patch("app.plugins.autosignin.sites.nexuscaptcha.OcrHelper") as ocr:
        ocr.return_value.get_captcha_text.return_value = ocr_text
        result = SiQi().signin(_SITE)
    return result, ocr, post_res, factory


def test_domain_selects_special_handler():
    """站点地址命中思齐处理器，相近域名不会误接手。"""
    plugin = object.__new__(AutoSignIn)
    plugin._site_schema = [SiQi]
    assert plugin._AutoSignIn__build_class("https://si-qi.xyz/") is SiQi
    assert SiQi.match("https://si-qi.xyz/attendance.php") is True
    assert SiQi.match("https://si-qi.xyz.example.com/") is False
    assert SiQi.match("https://other.example/") is False
    assert _NexusCaptcha.match("https://si-qi.xyz/") is False


def test_captcha_form_and_inline_answer_are_located():
    """表单带 imagehash 与验证码图；答案就在页面脚本里，已签到页两者都没有。"""
    page = _page("siqi_captcha_form.html")
    assert SiQi._captcha_form(page, "https://si-qi.xyz/attendance.php") == (_IMAGE_URL, _HASH, {})
    assert SiQi._page_captcha(page, _HASH) == _INLINE

    signed = _page("siqi_signed_page.html")
    assert SiQi._captcha_form(signed, "https://si-qi.xyz/attendance.php") is None
    assert SiQi._page_captcha(signed, _HASH) == ""


@pytest.mark.parametrize("source", [
    "var captchaString = '';",
    "var captchaString = 'TOOLONG';",
    "var captchaString = 'AB-123';",
    "var otherString = 'EB4PH3';",
])
def test_inline_answer_requires_six_alnum_characters(source):
    """只认六位字母数字的 captchaString，占位串、超长串与其它变量一律当作没有答案。"""
    assert SiQi._page_captcha(source, _HASH) == ""


def test_reads_inline_answer_and_submits_without_ocr():
    """页面已给答案时不调用 OCR，验证码与 imagehash 一起提交，成功页确认签到完成。"""
    result, ocr, post_res, factory = _signin(_page("siqi_captcha_form.html"), _page("siqi_success.html"))
    assert result == (True, "签到成功")
    ocr.return_value.get_captcha_text.assert_not_called()
    assert post_res.call_args.kwargs["url"] == "https://si-qi.xyz/attendance.php"
    assert post_res.call_args.kwargs["data"] == {"imagehash": _HASH, "imagestring": _INLINE}
    # 签到页下发的会话 cookie 合并进提交，用户配置不改；referer 指向签到页。
    request_kwargs = factory.call_args.kwargs
    assert request_kwargs["referer"] == "https://si-qi.xyz/attendance.php"
    assert "c_secure_uid=1" in request_kwargs["cookies"]


def test_missing_inline_answer_falls_back_to_ocr():
    """站点不再内联答案时回退 OCR，仍然用同一个 imagehash 提交。"""
    page = "\n".join(line for line in _page("siqi_captcha_form.html").splitlines()
                     if "captchaString" not in line and "captchaInput.value" not in line)
    result, ocr, post_res, _ = _signin(page, _page("siqi_success.html"), ocr_text="a1b2c3")
    assert result == (True, "签到成功")
    ocr.return_value.get_captcha_text.assert_called_once()
    assert post_res.call_args.kwargs["data"] == {"imagehash": _HASH, "imagestring": "a1b2c3"}


def test_already_signed_page_does_not_submit():
    """签到后的页面头部是「签到已得 N」，识别为已签到，不再提交也不再识别验证码。"""
    result, ocr, post_res, _ = _signin(_page("siqi_signed_page.html"), _page("siqi_success.html"))
    assert result == (True, "签到成功")
    ocr.return_value.get_captcha_text.assert_not_called()
    post_res.assert_not_called()


def test_submit_without_success_evidence_is_not_success():
    """提交后没有成功回执时不能判成功，文案带出站点返回的页面摘要。"""
    result, _, _, _ = _signin(_page("siqi_captcha_form.html"), _page("siqi_captcha_form.html"))
    assert result[0] is False
    assert result[1].startswith("签到失败，签到接口返回：")


def test_signin_evidence_vocabulary_covers_siqi_receipts():
    """成功响应「恭喜，已成功签到！」与已签到页的「签到已得 N」都算当天签到凭据，待签页不算。"""
    assert has_signin_evidence(_page("siqi_success.html")) is True
    assert has_signin_evidence(_page("siqi_signed_page.html")) is True
    # 带验证码表单的页面仍等待用户操作，不能当成已完成。
    assert has_signin_evidence(_page("siqi_captcha_form.html")) is False
